"""
Chat sin estado, el contrato nuevo de la opción C (DATA-04, issue #524).

Con `history` la conversación vive en Moodle: el backend no guarda pregunta,
respuesta, interacción ni gap, y devuelve métricas, la señal de gap con su
embedding, lo que queda del presupuesto y el consumo del pedido. Sin
`history` el flujo viejo sigue igual (lo cubren test_chat_moderation.py y el
resto).
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.auth.hmac import verify_hmac
from app.db.session import get_db
from app.infrastructure.redis_client import get_redis
from app.providers.embeddings import EmbeddingProvider, get_embedding_provider
from app.providers.llm import (
    CompletionResult,
    LLMProvider,
    StreamToken,
    StreamUsage,
    get_llm_provider,
)
from app.shared.middleware import RequestIDMiddleware

_PAYLOAD = {
    "question": "¿Qué es el teorema de Bayes?",
    "course_id": 1,
    "user_id": 7,
    "visible_cmids": [101],
    "history": [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola, ¿en qué te ayudo?"},
    ],
    "token_limit_hourly": 5000,
    "token_limit_daily": 20000,
}

_NOT_FLAGGED = CompletionResult(text='{"flagged": false, "categories": []}')


_SELF_CONTAINED = CompletionResult(text='{"depends_on_context": false, "question": ""}')


def _replies(
    answer: CompletionResult,
    *,
    moderation: CompletionResult = _NOT_FLAGGED,
    context: CompletionResult | Exception = _SELF_CONTAINED,
):
    """Doble del LLM que responde según qué llamada es, no según el orden: la
    moderación y la pregunta con contexto corren en paralelo."""

    async def reply(messages, **_kwargs):
        system = messages[0]["content"]
        if "`historial`" in system:
            if isinstance(context, Exception):
                raise context
            return context
        return moderation if '"flagged"' in system else answer

    return reply


def _answer(text: str = "La respuesta es Bayes.") -> CompletionResult:
    return CompletionResult(
        text=text,
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        model="gpt-test",
        provider="openai",
        fallback=True,
    )


@pytest.fixture
def mock_db():
    db = AsyncMock()
    db.add = MagicMock()
    return db


@pytest.fixture
def mock_embeddings():
    emb = AsyncMock(spec=EmbeddingProvider)
    emb.embed.return_value = [0.25] * 4
    return emb


@pytest.fixture
def mock_llm():
    llm = AsyncMock(spec=LLMProvider)
    # Sin key propia del usuario (BYOK): la cadena de la facultad de siempre.
    llm.has_user_llm = False
    llm.is_user_only = False
    llm.institutional = MagicMock(return_value=llm)
    return llm


@pytest.fixture
def mock_redis():
    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[1, True])
    redis_mock = MagicMock()
    redis_mock.pipeline.return_value = pipe
    redis_mock.mget = AsyncMock(return_value=[b"300", None])
    redis_mock.get = AsyncMock(return_value=b"4")
    redis_mock.decrby = AsyncMock()
    return redis_mock


@pytest.fixture
async def client(mock_db, mock_embeddings, mock_llm, mock_redis):
    from app.chat.router import router

    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.include_router(router, prefix="/api/v1/chat")
    app.dependency_overrides[verify_hmac] = lambda: b"test-body"
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_embedding_provider] = lambda: mock_embeddings
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_redis] = lambda: mock_redis

    settings = SimpleNamespace(
        moderation_enabled=True, moderation_api_key=None, moderation_fail_open=True
    )
    with patch("app.shared.moderation.get_settings", return_value=settings):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            yield c


async def test_stateless_messages_saves_nothing_and_returns_what_moodle_stores(
    client, mock_db, mock_llm, mock_embeddings
):
    mock_llm.chat_completion.side_effect = _replies(_answer())
    with patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])):
        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] is None
    assert body["messages"] == []
    assert body["answer"] == "La respuesta es Bayes."
    assert body["metrics"]["model"] == "gpt-test"
    assert body["metrics"]["fallback"] is True
    assert body["metrics"]["total_tokens"] == 120
    # Sin fragmentos el material no respondió: es gap, con su embedding.
    assert body["gap"]["is_gap"] is True
    assert body["gap"]["embedding"] == [0.25] * 4
    # Presupuesto con los límites que mandó Moodle.
    assert body["budget"]["hourly"] == {
        "limit": 5000,
        "used": 300,
        "remaining": 4700,
        "resets_in_sec": body["budget"]["hourly"]["resets_in_sec"],
    }
    assert body["budget"]["daily"]["limit"] == 20000
    # DEF-12: también las consultas del día, que tienen su propio tope.
    assert body["budget"]["requests"]["used"] == 4
    assert body["budget"]["requests"]["remaining"] == (
        body["budget"]["requests"]["limit"] - 4
    )
    # Nada guardado en la base del backend. (El único commit es el que libera
    # la conexión antes del LLM, DEF-09: no escribe nada porque no hay add.)
    mock_db.add.assert_not_called()


async def test_stateless_messages_sends_moodle_history_to_the_llm(client, mock_llm):
    mock_llm.chat_completion.side_effect = _replies(_answer())
    with patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])):
        await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    sent = mock_llm.chat_completion.await_args_list[-1].args[0]
    roles_and_text = [(m["role"], m["content"]) for m in sent[1:]]
    assert roles_and_text[:2] == [
        ("user", "Hola"),
        ("assistant", "Hola, ¿en qué te ayudo?"),
    ]
    assert roles_and_text[-1][0] == "user"
    assert "Bayes" in roles_and_text[-1][1]


async def test_a_good_answer_is_not_a_gap_and_has_no_embedding(
    client, mock_llm, mock_embeddings
):
    chunk = SimpleNamespace(
        similarity=0.9,
        content="Bayes",
        document_filename="a.pdf",
        document_id=None,
        chunk_index=0,
        course_id=1,
    )
    mock_llm.chat_completion.side_effect = _replies(_answer())
    with (
        patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[chunk])),
        patch("app.chat.router.format_context_for_prompt", return_value="ctx"),
    ):
        body = (await client.post("/api/v1/chat/messages", json=_PAYLOAD)).json()

    assert body["gap"]["is_gap"] is False
    assert body["gap"]["embedding"] is None
    assert body["metrics"]["has_relevant_context"] is True
    mock_embeddings.embed.assert_not_called()


async def test_history_is_limited_to_ten_messages(client):
    payload = {
        **_PAYLOAD,
        "history": [{"role": "user", "content": f"m{i}"} for i in range(11)],
    }
    response = await client.post("/api/v1/chat/messages", json=payload)
    assert response.status_code == 422


async def test_stateless_stream_puts_everything_in_done(
    client, mock_db, mock_llm, mock_embeddings
):
    mock_llm.chat_completion.return_value = _NOT_FLAGGED

    async def fake_stream(_messages, **_kwargs):
        yield StreamToken(text="Hola ")
        yield StreamToken(text="Bayes")
        yield StreamUsage(
            prompt_tokens=50,
            completion_tokens=5,
            total_tokens=55,
            model="gemini-test",
            provider="google",
        )

    mock_llm.chat_completion_stream = fake_stream

    @asynccontextmanager
    async def session_factory():
        yield mock_db

    with (
        patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])),
        patch("app.chat.router.get_session_factory", return_value=session_factory),
    ):
        response = await client.post("/api/v1/chat/stream", json=_PAYLOAD)

    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [e["type"] for e in events]
    assert kinds == ["meta", "token", "token", "answer_meta", "done"]
    assert "session_id" not in events[0]
    done = events[-1]
    assert "assistant_message_id" not in done
    assert done["total_tokens"] == 55
    assert done["metrics"]["model"] == "gemini-test"
    assert done["gap"]["is_gap"] is True
    assert done["gap"]["embedding"] == [0.25] * 4
    assert done["budget"]["daily"]["limit"] == 20000
    assert done["budget"]["requests"]["used"] == 4
    assert isinstance(done["usage"], list)
    # Nada guardado (el commit que libera la conexión antes del LLM, DEF-09,
    # no escribe nada porque no hay add).
    mock_db.add.assert_not_called()


async def test_stream_with_a_failing_user_key_charges_nothing_and_flags_the_error(
    client, mock_db, mock_llm, mock_redis
):
    """BYOK: la facultad y la key del usuario fallaron al abrir el stream. No
    se generó nada, así que no se descuenta nada del límite, y el error trae el
    código con el que el widget ofrece ir a "Mi API key"."""
    from app.providers.user_llm import UserLLMError

    mock_llm.chat_completion.return_value = _NOT_FLAGGED

    async def failing_stream(_messages, **_kwargs):
        raise UserLLMError("rejected", "openai", "gpt-x")
        yield  # pragma: no cover — lo vuelve un generador async

    mock_llm.chat_completion_stream = failing_stream

    @asynccontextmanager
    async def session_factory():
        yield mock_db

    with (
        patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])),
        patch("app.chat.router.get_session_factory", return_value=session_factory),
    ):
        response = await client.post("/api/v1/chat/stream", json=_PAYLOAD)

    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    error = events[-1]
    assert (error["type"], error["code"], error["reason"]) == (
        "error",
        "user_llm_failed",
        "rejected",
    )
    assert error["detail"].startswith("OpenAI rechazó tu API key")
    # Lo reservado al entrar se devolvió entero en las dos ventanas.
    moves: dict[str, int] = {}
    for call in mock_redis.pipeline.return_value.incrby.call_args_list:
        key, amount = call.args
        moves[key] = moves.get(key, 0) + amount
    assert moves and all(total == 0 for total in moves.values())


# ─────────────────────────────────────────────────────────────
# DEF-09: no retener la conexión a la base mientras responde el LLM
# ─────────────────────────────────────────────────────────────
# Con la transacción del retrieval abierta durante el LLM, cada chat en vuelo
# ocupa una conexión del pool por varios segundos; bajo carga el pool se
# llena y los requests se quedan esperando. El chat tiene que cerrar la
# transacción (commit, que libera la conexión) ANTES de llamar al LLM.


async def test_messages_releases_the_db_connection_before_calling_the_llm(
    client, mock_db, mock_llm
):
    """Criterio: cuando se pide la respuesta al LLM, la transacción ya se cerró."""
    # Arrange: el doble del LLM anota si la sesión ya había hecho commit.
    seen = []

    async def answer(messages, **_kwargs):
        seen.append(mock_db.commit.await_count)
        return _NOT_FLAGGED if len(seen) == 1 else _answer()

    mock_llm.chat_completion.side_effect = answer

    # Act.
    with patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])):
        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    # Assert: la llamada de la respuesta (la última, después de la
    # moderación y de la pregunta con contexto) ocurre con la conexión ya liberada.
    assert response.status_code == 200
    assert seen[-1] >= 1
    mock_db.add.assert_not_called()


async def test_stream_releases_the_db_connection_before_streaming(
    client, mock_db, mock_llm
):
    """Criterio: el stream tampoco retiene la conexión mientras el LLM escribe."""
    # Arrange.
    mock_llm.chat_completion.return_value = _NOT_FLAGGED
    commits_when_streaming = []

    async def fake_stream(_messages, **_kwargs):
        commits_when_streaming.append(mock_db.commit.await_count)
        yield StreamToken(text="Hola")
        yield StreamUsage(prompt_tokens=5, completion_tokens=1, total_tokens=6)

    mock_llm.chat_completion_stream = fake_stream

    @asynccontextmanager
    async def session_factory():
        yield mock_db

    # Act.
    with (
        patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])),
        patch("app.chat.router.get_session_factory", return_value=session_factory),
    ):
        response = await client.post("/api/v1/chat/stream", json=_PAYLOAD)

    # Assert.
    assert response.status_code == 200
    assert commits_when_streaming == [1]
    mock_db.add.assert_not_called()


def test_require_session_rejects_a_missing_session():
    """Criterio (SonarCloud python:S5779): sin sesión, una excepción explícita
    (no un assert, que el except del stream se tragaría)."""
    from app.chat.router import _require_session

    # Act / Assert.
    with pytest.raises(RuntimeError, match="sin sesión"):
        _require_session(None, None)


# ─────────────────────────────────────────────────────────────
# ASIST-07: mensajes que dependen de la conversación
# ─────────────────────────────────────────────────────────────

_FOLLOWUP = {**_PAYLOAD, "question": "explicamelo mejor"}
_STANDALONE = "¿Podés explicar mejor el teorema de Bayes?"


def _rewritten(**kwargs) -> CompletionResult:
    return CompletionResult(
        text=json.dumps({"depends_on_context": True, "question": _STANDALONE}),
        **kwargs,
    )


def _charged(mock_redis) -> dict[str, int]:
    """Lo que quedó sumado a cada contador de tokens, sin las reservas devueltas."""
    moves: dict[str, int] = {}
    for call in mock_redis.pipeline.return_value.incrby.call_args_list:
        key, amount = call.args
        moves[key] = moves.get(key, 0) + amount
    return moves


async def test_followup_searches_with_the_standalone_question(
    client, mock_llm, mock_embeddings
):
    """La búsqueda y el gap usan la pregunta completa. El LLM recibe el mensaje
    original y, en el system prompt, la interpretación."""
    mock_llm.chat_completion.side_effect = _replies(_answer(), context=_rewritten())
    retrieve = AsyncMock(return_value=[])
    with patch("app.chat.router.retrieve_context", new=retrieve):
        body = (await client.post("/api/v1/chat/messages", json=_FOLLOWUP)).json()

    assert retrieve.await_args.kwargs["question"] == _STANDALONE
    mock_embeddings.embed.assert_awaited_once_with(_STANDALONE)
    assert body["standalone_question"] == _STANDALONE
    sent = mock_llm.chat_completion.await_args_list[-1].args[0]
    assert sent[-1]["content"].startswith("explicamelo mejor")
    assert _STANDALONE in sent[0]["content"]
    assert all(_STANDALONE not in m["content"] for m in sent[1:])


async def test_failed_rewrite_searches_with_the_original_message(client, mock_llm):
    mock_llm.chat_completion.side_effect = _replies(
        _answer(), context=RuntimeError("proveedor caído")
    )
    retrieve = AsyncMock(return_value=[])
    alert = AsyncMock()
    with (
        patch("app.chat.router.retrieve_context", new=retrieve),
        patch("app.chat.router.record_context_failure_and_maybe_alert", new=alert),
    ):
        response = await client.post("/api/v1/chat/messages", json=_FOLLOWUP)

    assert response.status_code == 200
    # El chat responde igual: la alerta es la única forma de enterarse.
    alert.assert_awaited_once()
    assert alert.await_args.kwargs == {"endpoint": "messages"}
    assert retrieve.await_args.kwargs["question"] == "explicamelo mejor"
    assert response.json()["standalone_question"] is None


async def test_first_message_makes_no_extra_llm_call(client, mock_llm):
    mock_llm.chat_completion.side_effect = _replies(_answer())
    with patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])):
        await client.post("/api/v1/chat/messages", json={**_PAYLOAD, "history": []})

    # Moderación y respuesta.
    assert mock_llm.chat_completion.await_count == 2


async def test_rewrite_tokens_count_towards_the_budget(client, mock_llm, mock_redis):
    mock_llm.chat_completion.side_effect = _replies(
        _answer(), context=_rewritten(total_tokens=70)
    )
    with patch("app.chat.router.retrieve_context", new=AsyncMock(return_value=[])):
        await client.post("/api/v1/chat/messages", json=_FOLLOWUP)

    # 120 de la respuesta + 70 de la reescritura, en las dos ventanas.
    assert list(_charged(mock_redis).values()) == [190, 190]


async def test_blocked_message_does_not_wait_for_the_rewrite(client, mock_llm):
    """Un mensaje bloqueado corta la reescritura y nunca llega a la búsqueda."""
    cancelled = asyncio.Event()

    async def reply(messages, **_kwargs):
        if "`historial`" in messages[0]["content"]:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        # Le da lugar a la otra tarea, como una llamada real.
        await asyncio.sleep(0)
        return CompletionResult(text='{"flagged": true, "categories": ["x"]}')

    mock_llm.chat_completion.side_effect = reply
    retrieve = AsyncMock(return_value=[])
    with patch("app.chat.router.retrieve_context", new=retrieve):
        response = await client.post("/api/v1/chat/messages", json=_FOLLOWUP)

    assert response.status_code == 400
    assert cancelled.is_set()
    retrieve.assert_not_awaited()


async def test_byok_rewrite_waits_for_moderation(client, mock_llm, mock_redis):
    """Con solo la key del usuario, su proveedor no recibe nada antes de
    moderar, y lo que gasta no cuenta contra su límite."""
    steps: list[str] = []
    institution = AsyncMock(spec=LLMProvider)

    async def moderate(_messages, **_kwargs):
        steps.append("moderation")
        await asyncio.sleep(0)
        steps.append("moderated")
        return _NOT_FLAGGED

    async def user_reply(messages, **_kwargs):
        if "`historial`" in messages[0]["content"]:
            steps.append("context")
            return _rewritten(total_tokens=70, byok=True)
        return replace(_answer(), byok=True)

    institution.chat_completion.side_effect = moderate
    mock_llm.is_user_only = True
    mock_llm.institutional = MagicMock(return_value=institution)
    mock_llm.chat_completion.side_effect = user_reply
    retrieve = AsyncMock(return_value=[])
    with patch("app.chat.router.retrieve_context", new=retrieve):
        await client.post("/api/v1/chat/messages", json=_FOLLOWUP)

    assert steps == ["moderation", "moderated", "context"]
    assert retrieve.await_args.kwargs["question"] == _STANDALONE
    assert all(total == 0 for total in _charged(mock_redis).values())


async def test_stream_searches_with_the_standalone_question(
    client, mock_db, mock_llm, mock_embeddings
):
    mock_llm.chat_completion.side_effect = _replies(_answer(), context=_rewritten())
    sent: list[dict[str, str]] = []

    async def fake_stream(messages, **_kwargs):
        sent.extend(messages)
        yield StreamToken(text="Bayes")

    mock_llm.chat_completion_stream = fake_stream

    @asynccontextmanager
    async def session_factory():
        yield mock_db

    retrieve = AsyncMock(return_value=[])
    with (
        patch("app.chat.router.retrieve_context", new=retrieve),
        patch("app.chat.router.get_session_factory", return_value=session_factory),
    ):
        response = await client.post("/api/v1/chat/stream", json=_FOLLOWUP)

    done = json.loads(response.text.strip().splitlines()[-1][len("data: ") :])
    assert done["type"] == "done"
    assert done["standalone_question"] == _STANDALONE
    assert retrieve.await_args.kwargs["question"] == _STANDALONE
    mock_embeddings.embed.assert_awaited_once_with(_STANDALONE)
    assert sent[-1]["content"].startswith("explicamelo mejor")
