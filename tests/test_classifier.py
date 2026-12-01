"""Clasificación de mensajes por lotes (ASIST-07, #726)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.auth.hmac import verify_hmac
from app.infrastructure.redis_client import get_redis
from app.providers.llm import CompletionResult, LLMProvider, get_llm_provider

_URL = "/api/v1/analytics/classify-messages"
_HISTORY = [{"role": "user", "content": "qué es una derivada?"}]
_PAYLOAD = {
    "course_id": 1,
    "course_name": "Análisis",
    "topics": [{"id": 70, "name": "Derivadas"}, {"id": 90, "name": "Matrices"}],
    "messages": [
        {
            "id": 501,
            "question": "explicamelo mejor",
            "history": _HISTORY,
            "answer": "Mide el cambio.",
        },
        {"id": 502, "question": "qué es una integral?", "answer": "Es un área."},
    ],
}


def _result(id_=0, category="academic", followup="none", topic_id=None, new_topic=None):
    return {
        "id": id_,
        "category": category,
        "followup": followup,
        "topic_id": topic_id,
        "new_topic": new_topic,
    }


@pytest.fixture
def mock_llm():
    llm = AsyncMock(spec=LLMProvider)
    llm.institutional = MagicMock(return_value=llm)
    return llm


@pytest.fixture
async def classify(mock_llm):
    from app.analytics.router import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/analytics")
    app.dependency_overrides[verify_hmac] = lambda: b"test-body"
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm

    async def run(results, payload=None):
        if isinstance(results, Exception):
            mock_llm.chat_completion.side_effect = results
        else:
            text = (
                results
                if isinstance(results, str)
                else json.dumps({"results": results})
            )
            mock_llm.chat_completion.return_value = CompletionResult(text=text)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(_URL, json=payload or _PAYLOAD)

    return run


async def test_requires_hmac():
    from app.analytics.router import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/analytics")
    app.dependency_overrides[get_redis] = lambda: AsyncMock()
    app.dependency_overrides[get_llm_provider] = lambda: AsyncMock(spec=LLMProvider)
    headers = {
        "Authorization": "Bearer otra-key",
        "X-Timestamp": "1",
        "X-Nonce": "n",
        "X-Signature": "firma",
    }
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(_URL, json=_PAYLOAD, headers=headers)
    assert response.status_code == 401


async def test_positions_are_mapped_back_to_moodle_ids(classify):
    response = await classify(
        [
            _result(1, new_topic="  integrales \n definidas "),
            _result(0, followup="clarification", topic_id=0),
        ]
    )
    assert response.json()["results"] == [
        {
            "id": 501,
            "category": "academic",
            "followup": "clarification",
            "topic_id": 70,
            "new_topic": None,
        },
        {
            "id": 502,
            "category": "academic",
            "followup": "none",
            "topic_id": None,
            "new_topic": "Integrales definidas",
        },
    ]


async def test_context_goes_to_the_llm_as_json_data(classify, mock_llm):
    await classify([])
    data = json.loads(mock_llm.chat_completion.await_args.args[0][1]["content"])
    assert data["temas"][1] == {"topic_id": 1, "nombre": "Matrices"}
    assert data["mensajes"] == [
        {
            "id": 0,
            "pregunta": "explicamelo mejor",
            "conversacion_anterior": [
                {"rol": "alumno", "texto": "qué es una derivada?"}
            ],
            "respuesta": "Mide el cambio.",
        },
        # Sin conversación anterior, la respuesta no se usa.
        {"id": 1, "pregunta": "qué es una integral?"},
    ]
    assert "reasoning_effort" not in mock_llm.chat_completion.await_args.kwargs
    mock_llm.institutional.assert_called_once()


async def test_without_history_there_is_no_followup_and_unclear_is_nocontext(classify):
    response = await classify(
        [
            _result(0, "unclear", "clarification"),
            _result(1, "unclear", "clarification"),
        ]
    )
    results = response.json()["results"]
    assert (results[0]["category"], results[0]["followup"]) == (
        "unclear",
        "clarification",
    )
    assert (results[1]["category"], results[1]["followup"]) == ("nocontext", "none")


async def test_only_academic_messages_keep_a_topic(classify):
    response = await classify(
        [_result(0, "inappropriate", topic_id=0, new_topic="Insultos")]
    )
    result = response.json()["results"][0]
    assert (result["topic_id"], result["new_topic"]) == (None, None)


@pytest.mark.parametrize(
    "item",
    [
        "texto",
        _result(id_=2, topic_id=0),
        _result(id_=-1, topic_id=0),
        _result(id_=True, topic_id=0),
        _result(id_="0", topic_id=0),
        _result(category="otra"),
        _result(category="nocontext"),
        _result(category=["academic"]),
        _result(followup="quizás", topic_id=0),
        _result(followup={}, topic_id=0),
        _result(),
        _result(topic_id=2),
        _result(topic_id=True),
        _result(new_topic="   "),
        _result(new_topic="x" * 81),
    ],
)
async def test_invalid_results_are_left_out(classify, item):
    response = await classify([item])
    assert response.status_code == 200
    assert response.json()["results"] == []


async def test_contradictory_results_are_left_out(classify):
    response = await classify(
        [
            _result(0, topic_id=0),
            _result(0, topic_id=1),
            _result(1, topic_id=1),
            _result(1, topic_id=1),
        ]
    )
    assert [r["id"] for r in response.json()["results"]] == [502]


@pytest.mark.parametrize("text", ["no es json", "", "[]", '{"results": 3}'])
async def test_unreadable_answer_returns_no_results(classify, text):
    response = await classify(text)
    assert (response.status_code, response.json()["results"]) == (200, [])


async def test_llm_failure_is_503(classify):
    assert (await classify(RuntimeError("caído"))).status_code == 503


@pytest.mark.parametrize("count", [0, 11])
async def test_batch_size_is_limited(classify, count):
    messages = [{"id": i + 1, "question": "x"} for i in range(count)]
    response = await classify([], {**_PAYLOAD, "messages": messages})
    assert response.status_code == 422


async def test_rewritten_message_is_a_followup_even_if_the_llm_says_none(classify):
    message = {**_PAYLOAD["messages"][0], "standalone_question": "Explicame derivadas"}
    response = await classify(
        [_result(0, topic_id=0)], {**_PAYLOAD, "messages": [message]}
    )
    assert response.json()["results"][0]["followup"] == "followup"
