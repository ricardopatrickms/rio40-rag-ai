"""Cliente do Gemini: regra de raciocínio (mesmos casos do teste do Laravel),
linha de consumo, mapa de erros e a nova tentativa única."""

import httpx
import pytest
from pydantic import SecretStr

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.llm.gemini import ModelCall, thinking_config_for, usage_line
from kontaty_ai.settings import get_settings
from tests.fake_gemini import USAGE, FakeGemini, text_response

ZERO = {"thinkingBudget": 0}
CALL = ModelCall(system="s", contents=[{"role": "user", "parts": [{"text": "oi"}]}], temperature=0.2)
JSON_CALL = ModelCall(
    system="s",
    contents=[{"role": "user", "parts": [{"text": "oi"}]}],
    temperature=0.4,
    response_schema={"type": "object"},
)


# Mesmos casos de tests/Feature/GeminiThinkingConfigTest.php::test_conversao_por_modelo
@pytest.mark.parametrize(
    ("model", "config", "expected"),
    [
        ("gemini-2.5-flash-lite", ZERO, {"thinkingBudget": 0}),
        ("models/gemini-2.0-flash", ZERO, {"thinkingBudget": 0}),
        ("gemini-3.6-flash", ZERO, {"thinkingLevel": "minimal"}),
        ("gemini-3.8-flash", ZERO, {"thinkingLevel": "low"}),
        ("gemini-4-carbon", ZERO, {"thinkingLevel": "low"}),
        ("gemini-3.5-flash-lite", {"thinkingBudget": 4096}, {"thinkingLevel": "medium"}),
        ("gemini-3.5-flash-lite", {"thinkingLevel": "high"}, {"thinkingLevel": "high"}),
        # Além do Laravel: faixas do orçamento e o prefixo em maiúsculas.
        ("gemini-3.5-flash-lite", {"thinkingBudget": 1024}, {"thinkingLevel": "low"}),
        ("gemini-3.5-flash-lite", {"thinkingBudget": 9000}, {"thinkingLevel": "high"}),
        ("models/Gemini-3.8-Flash-Lite", ZERO, {"thinkingLevel": "low"}),
    ],
)
def test_regra_de_raciocinio_igual_ao_laravel(model, config, expected) -> None:
    assert thinking_config_for(model, config) == expected


def test_linha_de_consumo_tem_os_campos_do_contrato() -> None:
    line = usage_line(USAGE, "gemini-3.5-flash-lite")
    assert set(line) == {
        "call_id",
        "kind",
        "model",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "thoughts_tokens",
        "total_tokens",
    }
    assert len(line["call_id"]) == 32 and int(line["call_id"], 16) >= 0
    assert line | {"call_id": "x"} == {
        "call_id": "x",
        "kind": "generation",
        "model": "gemini-3.5-flash-lite",
        "input_tokens": 120,
        "output_tokens": 30,
        "cached_tokens": 8,
        "thoughts_tokens": 5,
        "total_tokens": 155,
    }


def test_linha_de_consumo_sem_campos_opcionais() -> None:
    line = usage_line({"promptTokenCount": 10, "candidatesTokenCount": 4}, "m")
    assert (line["cached_tokens"], line["thoughts_tokens"], line["total_tokens"]) == (0, 0, 14)
    assert usage_line(None, "m")["total_tokens"] == 0
    assert usage_line(USAGE, "m")["call_id"] != usage_line(USAGE, "m")["call_id"]


async def test_corpo_igual_ao_do_laravel_e_chave_no_cabecalho() -> None:
    fake = FakeGemini(text_response("  resposta  "))
    result = await fake.client().generate(CALL)

    assert result.text == "resposta"
    assert result.model == "gemini-3.5-flash-lite"
    assert len(result.usage) == 1
    request = fake.requests[0]
    assert str(request.url) == "http://gemini.test/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert request.headers["x-goog-api-key"] == "test-gemini-key"
    assert fake.bodies[0] == {
        "systemInstruction": {"parts": [{"text": "s"}]},
        "contents": [{"role": "user", "parts": [{"text": "oi"}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }


async def test_partes_de_raciocinio_ficam_de_fora() -> None:
    response = text_response("x")
    response["candidates"][0]["content"]["parts"] = [
        {"text": "pensando...", "thought": True},
        {"text": "resposta final"},
    ]
    result = await FakeGemini(response).client().generate(CALL)
    assert result.text == "resposta final"


@pytest.mark.parametrize(
    ("item", "status", "code", "retryable"),
    [
        (402, 502, "llm_quota", False),
        (429, 503, "llm_rate_limited", True),
        (500, 503, "llm_unavailable", True),
        (503, 503, "llm_unavailable", True),
        (400, 502, "llm_rejected", False),
        (403, 502, "llm_rejected", False),
        (httpx.ReadTimeout("lento"), 503, "llm_unavailable", True),
        (httpx.ConnectError("fora"), 503, "llm_unavailable", True),
    ],
)
async def test_mapa_de_erros_do_contrato(item, status, code, retryable) -> None:
    fake = FakeGemini(item)
    with pytest.raises(ServiceError) as err:
        await fake.client().generate(CALL)
    assert (err.value.status, err.value.code, err.value.retryable) == (status, code, retryable)
    # Erro do Gemini não é tentado de novo aqui: quem decide é o Laravel.
    assert len(fake.requests) == 1
    # O corpo do erro do Gemini (que pode ecoar a entrada) não vai na mensagem.
    assert "Maria" not in err.value.message and "123.456" not in err.value.message


async def test_json_invalido_tenta_uma_vez_de_novo() -> None:
    fake = FakeGemini(text_response("isto não é json"), text_response('{"opcao": 2}'))
    result = await fake.client().generate(JSON_CALL)
    assert result.data == {"opcao": 2}
    assert len(fake.requests) == 2
    # As duas chamadas foram cobradas pelo Gemini: duas linhas de consumo.
    assert len(result.usage) == 2
    assert result.usage[0]["call_id"] != result.usage[1]["call_id"]


@pytest.mark.parametrize("second", ["[1, 2]", "", "{quebrado"])
async def test_json_invalido_duas_vezes_vira_llm_invalid_output(second) -> None:
    fake = FakeGemini(text_response("nada"), text_response(second))
    with pytest.raises(ServiceError) as err:
        await fake.client().generate(JSON_CALL)
    assert (err.value.status, err.value.code, err.value.retryable) == (502, "llm_invalid_output", False)
    assert len(fake.requests) == 2


async def test_saida_vazia_tenta_de_novo_e_depois_falha() -> None:
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 5}}
    fake = FakeGemini(text_response("   "), text_response("agora sim"))
    assert (await fake.client().generate(CALL)).text == "agora sim"

    fake = FakeGemini(blocked, blocked)
    with pytest.raises(ServiceError) as err:
        await fake.client().generate(CALL)
    assert err.value.code == "llm_invalid_output"
    assert len(fake.requests) == 2


async def test_sem_chave_nao_chama_o_gemini() -> None:
    settings = get_settings().model_copy(update={"gemini_api_key": SecretStr("")})
    fake = FakeGemini()
    with pytest.raises(ServiceError) as err:
        await fake.client(settings).generate(CALL)
    assert err.value.code == "not_configured"
    assert fake.requests == []
