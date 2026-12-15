"""Embeddings: corpo do batchEmbedContents, lotes de 100, consumo e erros."""

import httpx
import pytest

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.rag.embeddings import document_text, query_text
from tests.fake_gemini import FakeEmbeddings


def test_prefixos_do_gemini_embedding_2() -> None:
    assert document_text("Planos", "Custa 99.") == "title: Planos | text: Custa 99."
    assert query_text("quanto custa?") == "task: search result | query: quanto custa?"


async def test_corpo_sem_task_type_e_com_768_dimensoes() -> None:
    fake = FakeEmbeddings()
    out = await fake.client().embed(["a", "b"])
    assert len(out.vectors) == 2 and len(out.vectors[0]) == 768
    req = fake.requests[0]
    assert req.url.path == "/v1beta/models/gemini-embedding-2:batchEmbedContents"
    assert req.headers["x-goog-api-key"] == "test-gemini-key"
    assert fake.bodies[0] == {
        "requests": [
            {
                "model": "models/gemini-embedding-2",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": 768,
            }
            for t in ("a", "b")
        ]
    }
    assert "taskType" not in req.content.decode()


async def test_lotes_de_ate_100_com_uma_linha_de_consumo_por_lote() -> None:
    fake = FakeEmbeddings()
    texts = [f"texto {i} com quatro" for i in range(250)]
    out = await fake.client().embed(texts)
    assert [len(b["requests"]) for b in fake.bodies] == [100, 100, 50]
    assert len(out.vectors) == 250
    assert len(out.usage) == 3
    assert len({u["call_id"] for u in out.usage}) == 3
    first = out.usage[0]
    assert first | {"call_id": "x"} == {
        "call_id": "x",
        "kind": "embedding",
        "model": "gemini-embedding-2",
        "input_tokens": 400,
        "output_tokens": 0,
        "cached_tokens": 0,
        "thoughts_tokens": 0,
        "total_tokens": 400,
    }
    assert out.usage[2]["input_tokens"] == 200
    # A ordem dos vetores é a dos textos.
    assert out.vectors[137] == (await FakeEmbeddings().client().embed([texts[137]])).vectors[0]


async def test_sem_contagem_na_resposta_estima() -> None:
    fake = FakeEmbeddings({"embeddings": [{"values": [0.1] * 768}]})
    out = await fake.client().embed(["12345678"])
    assert out.usage[0]["input_tokens"] == 2


@pytest.mark.parametrize(
    ("status", "code", "http", "retryable"),
    [
        (402, "llm_quota", 502, False),
        (429, "llm_rate_limited", 503, True),
        (500, "llm_unavailable", 503, True),
        (400, "llm_rejected", 502, False),
    ],
)
async def test_mapa_de_erros_da_etapa_3(status, code, http, retryable) -> None:
    with pytest.raises(ServiceError) as err:
        await FakeEmbeddings(status).client().embed(["Maria CPF 123.456.789-09 quer o plano"])
    assert (err.value.code, err.value.status, err.value.retryable) == (code, http, retryable)
    assert "Maria" not in err.value.message and "123.456" not in err.value.message


async def test_400_resume_a_mensagem_sem_o_texto() -> None:
    with pytest.raises(ServiceError) as err:
        await FakeEmbeddings(400).client().embed(["material secreto da empresa sobre a promoção de natal"])
    msg = err.value.message
    assert "INVALID_ARGUMENT" in msg
    assert "secreto" not in msg and "promoção" not in msg


async def test_timeout_vira_llm_unavailable() -> None:
    with pytest.raises(ServiceError) as err:
        await FakeEmbeddings(httpx.ReadTimeout("t")).client().embed(["a"])
    assert err.value.code == "llm_unavailable" and err.value.retryable


async def test_resposta_com_menos_vetores_e_saida_invalida() -> None:
    fake = FakeEmbeddings({"embeddings": [{"values": [0.1] * 768}], "usageMetadata": {"promptTokenCount": 3}})
    with pytest.raises(ServiceError) as err:
        await fake.client().embed(["a", "b"])
    assert err.value.code == "llm_invalid_output"


async def test_vetor_com_dimensao_errada_e_saida_invalida() -> None:
    fake = FakeEmbeddings({"embeddings": [{"values": [0.1] * 3072}]})
    with pytest.raises(ServiceError) as err:
        await fake.client().embed(["a"])
    assert err.value.code == "llm_invalid_output"
