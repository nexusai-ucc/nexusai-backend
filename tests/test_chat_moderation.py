"""
Tests de moderación de contenido integrada en POST /chat/messages.

Misma estrategia de aislamiento que test_chat_message_feedback.py: mini
FastAPI solo con el chat router, dependencias mockeadas, sin llamadas
reales a Postgres, Redis ni APIs externas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.auth.hmac import verify_hmac
from app.db.session import get_db
from app.infrastructure.redis_client import get_redis
from app.providers.embeddings import EmbeddingProvider, get_embedding_provider
from app.providers.llm import LLMProvider, get_llm_provider

_PAYLOAD = {
    "question": "¿Qué es el teorema de Bayes?",
    "course_id": 1,
    "user_id": 7,
    "visible_cmids": [101],
}


def _fake_message(**overrides):
    base = dict(
        id=uuid4(),
        role="assistant",
        content="Respuesta de prueba.",
        created_at=datetime.now(timezone.utc),
        token_count_prompt=10,
        token_count_completion=5,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _assign_id_on_add(obj):
    """Simula el default `id=uuid.uuid4` de los modelos (ChatSession/Message)
    que normalmente aplica SQLAlchemy al hacer flush contra un engine real."""
    if getattr(obj, "id", None) is None:
        obj.id = uuid4()


@pytest.fixture
def mock_db():
    db = AsyncMock()
    db.add = MagicMock(side_effect=_assign_id_on_add)

    query_result = MagicMock()
    query_result.all.return_value = []  # retrieve_context
    query_result.scalars.return_value.all.return_value = [
        _fake_message(role="user", content=_PAYLOAD["question"]),
        _fake_message(role="assistant", content="Respuesta de prueba."),
    ]
    db.execute = AsyncMock(return_value=query_result)
    return db


@pytest.fixture
def mock_embeddings():
    emb = AsyncMock(spec=EmbeddingProvider)
    emb.embed.return_value = [0.1] * 768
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
    pipe.execute = AsyncMock(
        return_value=[1, True]
    )  # 1 request en la ventana, bajo el límite
    redis_mock = MagicMock()
    redis_mock.pipeline.return_value = pipe
    return redis_mock


@pytest.fixture
async def client(mock_db, mock_embeddings, mock_llm, mock_redis):
    from app.chat.router import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/chat")
    app.dependency_overrides[verify_hmac] = lambda: b"test-body"
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_embedding_provider] = lambda: mock_embeddings
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    app.dependency_overrides[get_redis] = lambda: mock_redis

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


def _fake_settings(*, moderation_api_key=None, moderation_fail_open=True):
    return SimpleNamespace(
        moderation_enabled=True,
        moderation_api_key=moderation_api_key,
        moderation_fail_open=moderation_fail_open,
    )


async def test_messages_blocks_inappropriate_question_before_llm_answer(
    client, mock_db, mock_embeddings, mock_llm
):
    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.return_value = MagicMock(
            text='{"flagged": true, "categories": ["hate"]}'
        )

        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 400
    assert "no cumple" in response.json()["detail"].lower()

    # Se bloqueó ANTES de crear la sesión/persistir el mensaje del alumno y
    # antes del RAG — el único gasto fue el clasificador de moderación.
    mock_db.add.assert_not_called()
    mock_embeddings.embed.assert_not_called()
    assert mock_llm.chat_completion.await_count == 1


async def test_messages_allows_acceptable_question(
    client, mock_db, mock_embeddings, mock_llm
):
    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.side_effect = [
            MagicMock(text='{"flagged": false, "categories": []}'),  # clasificador
            MagicMock(  # respuesta real del chat
                text="La respuesta es...",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        ]

        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["answer"] == "La respuesta es..."
    assert mock_llm.chat_completion.await_count == 2


async def test_messages_moderation_failure_is_fail_safe_not_500(
    client, mock_db, mock_embeddings, mock_llm
):
    """Si la moderación falla por completo, el chat sigue funcionando
    (fail-open, el default) en vez de devolver un 500 al alumno."""
    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.side_effect = [
            Exception("proveedor caído durante la clasificación"),
            MagicMock(
                text="La respuesta es...",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        ]

        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["answer"] == "La respuesta es..."


async def test_messages_asks_for_english_when_the_question_is_in_english(
    client, mock_db, mock_embeddings, mock_llm
):
    """The prompts are in Spanish; without an explicit directive the answer came back in Spanish."""
    from app.shared.language import language_directive

    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.side_effect = [
            MagicMock(text='{"flagged": false, "categories": []}'),
            MagicMock(
                text="A foreign key references...",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        ]

        response = await client.post(
            "/api/v1/chat/messages",
            json={**_PAYLOAD, "question": "What does a foreign key do?"},
        )

    assert response.status_code == 200
    answer_messages = mock_llm.chat_completion.await_args_list[1].args[0]
    assert answer_messages[-1]["role"] == "user"
    assert answer_messages[-1]["content"].endswith(language_directive("en"))


async def test_messages_blocked_english_question_gets_an_english_message(
    client, mock_db, mock_embeddings, mock_llm
):
    from app.shared import moderation as moderation_module

    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.return_value = MagicMock(
            text='{"flagged": true, "categories": ["hate"]}'
        )

        response = await client.post(
            "/api/v1/chat/messages",
            json={
                **_PAYLOAD,
                "question": "What is the difference and why is it so bad?",
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"] == moderation_module.BLOCKED_MESSAGE_EN


async def _answer_messages_for(client, mock_llm, question, accept_language=None):
    """Post a question and return the messages the chat sent to the LLM for the answer."""
    with patch("app.shared.moderation.get_settings", return_value=_fake_settings()):
        mock_llm.chat_completion.side_effect = [
            MagicMock(text='{"flagged": false, "categories": []}'),
            MagicMock(text="ok", prompt_tokens=1, completion_tokens=1, total_tokens=2),
        ]
        headers = {"Accept-Language": accept_language} if accept_language else {}
        response = await client.post(
            "/api/v1/chat/messages",
            json={**_PAYLOAD, "question": question},
            headers=headers,
        )

    assert response.status_code == 200
    return mock_llm.chat_completion.await_args_list[1].args[0]


async def test_messages_short_english_question_follows_the_interface_language(
    client, mock_db, mock_embeddings, mock_llm
):
    """A two-word question such as "foreign key" has no function words to detect,
    so the interface language decides.

    Before the fallback, this kind of question was answered in Spanish even with
    Moodle in English."""
    from app.shared.language import language_directive

    with_header = await _answer_messages_for(client, mock_llm, "foreign key", "en")
    assert with_header[-1]["content"].endswith(language_directive("en"))

    mock_llm.reset_mock()
    without_header = await _answer_messages_for(client, mock_llm, "foreign key")
    assert "IMPORTANT: write your entire answer" not in without_header[-1]["content"]


async def test_messages_spanish_question_stays_spanish_with_an_english_interface(
    client, mock_db, mock_embeddings, mock_llm
):
    messages = await _answer_messages_for(
        client, mock_llm, "¿Qué es una clave foránea y para qué sirve?", "en"
    )

    assert "IMPORTANT: write your entire answer" not in messages[-1]["content"]


async def test_messages_without_visible_cmids_is_rejected(client, mock_db, mock_llm):
    payload = {k: v for k, v in _PAYLOAD.items() if k != "visible_cmids"}

    response = await client.post("/api/v1/chat/messages", json=payload)

    assert response.status_code == 422
    assert "visible_cmids" in response.json()["detail"]
    mock_llm.chat_completion.assert_not_called()
    mock_db.execute.assert_not_called()


async def test_messages_passes_visible_cmids_to_the_retriever(client, mock_llm):
    mock_llm.chat_completion.side_effect = [
        MagicMock(text='{"flagged": false, "categories": []}'),
        MagicMock(
            text="La respuesta es...",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    ]
    with (
        patch("app.shared.moderation.get_settings", return_value=_fake_settings()),
        patch(
            "app.chat.router.retrieve_context", new=AsyncMock(return_value=[])
        ) as retrieve,
    ):
        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 200
    retrieve.assert_awaited_once()
    assert retrieve.await_args.kwargs["visible_cmids"] == [101]


# ─────────────────────────────────────────────────────────────
# DEF-11 (#722): /messages y /stream se comportan igual
# ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("endpoint", ["messages", "stream"])
async def test_def11_llm_blocks_what_openai_did_not_flag(
    client, mock_db, mock_embeddings, mock_llm, endpoint
):
    openai_reply = MagicMock()
    openai_reply.json.return_value = {"results": [{"flagged": False}]}
    mock_llm.chat_completion.return_value = MagicMock(
        text='{"flagged": true, "categories": ["insulto"]}', total_tokens=20
    )

    with (
        patch(
            "app.shared.moderation.get_settings",
            return_value=_fake_settings(moderation_api_key="test-key"),
        ),
        patch(
            "app.shared.moderation.httpx.AsyncClient",
            return_value=MagicMock(
                __aenter__=AsyncMock(
                    return_value=MagicMock(post=AsyncMock(return_value=openai_reply))
                ),
                __aexit__=AsyncMock(return_value=False),
            ),
        ),
        patch(
            "app.chat.router.record_moderation_failure_and_maybe_alert",
            new=AsyncMock(),
        ) as alert,
    ):
        response = await client.post(f"/api/v1/chat/{endpoint}", json=_PAYLOAD)

    assert response.status_code == 400
    assert response.headers["X-NexusAI-Moderation"] == "content_blocked"
    # Tiene que seguir siendo texto: es lo que muestran los plugins instalados.
    assert isinstance(response.json()["detail"], str)
    # Solo se llamó al clasificador, no al modelo que responde.
    assert mock_llm.chat_completion.await_count == 1
    mock_llm.chat_stream.assert_not_called()
    mock_embeddings.embed.assert_not_called()
    mock_db.add.assert_not_called()
    alert.assert_not_awaited()


@pytest.mark.parametrize("endpoint", ["messages", "stream"])
async def test_def11_failed_moderation_is_not_reported_as_blocked_content(
    client, mock_llm, endpoint
):
    mock_llm.chat_completion.side_effect = Exception("proveedor caído")

    with (
        patch(
            "app.shared.moderation.get_settings",
            return_value=_fake_settings(moderation_fail_open=False),
        ),
        patch(
            "app.chat.router.record_moderation_failure_and_maybe_alert",
            new=AsyncMock(),
        ) as alert,
    ):
        response = await client.post(f"/api/v1/chat/{endpoint}", json=_PAYLOAD)

    assert response.status_code == 400
    assert response.headers["X-NexusAI-Moderation"] == "moderation_unavailable"
    assert isinstance(response.json()["detail"], str)
    alert.assert_awaited_once()
    assert alert.await_args.kwargs == {"endpoint": endpoint, "source": "fail_closed"}


async def test_def11_fail_open_lets_the_message_through_and_alerts(client, mock_llm):
    mock_llm.chat_completion.side_effect = [
        Exception("proveedor caído"),
        MagicMock(text="ok", prompt_tokens=1, completion_tokens=1, total_tokens=2),
    ]

    with (
        patch("app.shared.moderation.get_settings", return_value=_fake_settings()),
        patch(
            "app.chat.router.record_moderation_failure_and_maybe_alert",
            new=AsyncMock(),
        ) as alert,
    ):
        response = await client.post("/api/v1/chat/messages", json=_PAYLOAD)

    assert response.status_code == 200
    assert alert.await_args.kwargs == {"endpoint": "messages", "source": "fail_open"}
