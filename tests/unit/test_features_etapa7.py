"""Montagem das funcionalidades da etapa 7 igual ao caminho antigo.

`tests/fixtures/legacy_payloads_etapa7.json` foi gerado rodando o código PHP
do Laravel com Http::fake (tests/fixtures/gerar_legacy_payloads_etapa7.php):
é o corpo que o caminho antigo manda ao Gemini. Aqui, a mesma entrada pelo
contrato novo tem de produzir o mesmo corpo, campo por campo. As únicas
diferenças, por contrato, são as linhas do contato sem o telefone (o
gerador já as aplica no lado do PHP).
"""

import json
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.assistant import AssistantTurnRequest, PromptVars
from kontaty_ai.contracts.v1.copilot import CopilotChatRequest, CopilotSuggestRequest
from kontaty_ai.contracts.v1.reviews import ReviewRequest
from kontaty_ai.contracts.v1.training import InterpretRequest
from kontaty_ai.features import assistant, copilot_chat, copilot_suggest, review, training_interpret
from kontaty_ai.features.copilot_suggest import str_limit
from kontaty_ai.llm.gemini import GeminiClient, GenerationResult
from kontaty_ai.settings import get_settings

FIXTURES = json.loads((Path(__file__).parents[1] / "fixtures" / "legacy_payloads_etapa7.json").read_text())
COMMON = {"workspace_id": 7, "agent_id": 3, "mode": "shadow", "contact_ref": "c-abc"}

FEATURES: dict[str, tuple[ModuleType, type]] = {
    "copilot_chat": (copilot_chat, CopilotChatRequest),
    "copilot_suggest": (copilot_suggest, CopilotSuggestRequest),
    "review": (review, ReviewRequest),
    "training_interpret": (training_interpret, InterpretRequest),
}


def _client() -> GeminiClient:
    return GeminiClient(get_settings().model_copy(update={"gemini_model": "gemini-3.5-flash-lite"}))


def _payload(module: ModuleType, req) -> dict:
    return _client().payload(module.build(req).call)


def _assistant_payload(case_input: dict) -> dict:
    req = AssistantTurnRequest.model_validate(
        {"turn_id": "t1", "workspace_id": 7, "mode": "on", "user_ref": "u", **case_input}
    )
    call = assistant.model_call(assistant.system_prompt(req.prompt_vars), req.contents, req.tools)
    return _client().payload(call)


def _result(data: dict) -> GenerationResult:
    return GenerationResult(text=json.dumps(data), model="m", data=data)


def test_fixtures_cobrem_as_cinco_funcionalidades() -> None:
    assert {c["feature"] for c in FIXTURES} == {*FEATURES, "assistant"}


@pytest.mark.parametrize("case", FIXTURES, ids=lambda c: f"{c['feature']}-{c['case']}")
def test_corpo_igual_ao_do_caminho_antigo(case) -> None:
    if case["feature"] == "assistant":
        assert _assistant_payload(case["input"]) == case["payload"]
        return
    module, model = FEATURES[case["feature"]]
    req = model.model_validate({**COMMON, **case["input"]})
    assert _payload(module, req) == case["payload"]


# --- Texto dos prompts nas partes que mudam (cópia independente do PHP) -----


def _chat(**overrides) -> CopilotChatRequest:
    base = {
        **COMMON,
        "company_sections": [],
        "triage_script": None,
        "materials": [],
        "knowledge_mode": "full",
        "contact": {"name": "Carla", "status": "espera"},
        "conversation": [],
        "history": [],
        "message": "E agora?",
    }
    return CopilotChatRequest.model_validate({**base, **overrides})


def test_chat_contato_sem_telefone_e_sem_nome() -> None:
    assert copilot_chat.system_prompt(_chat()).endswith("\n\nContato atual: Carla. Status: espera.")
    sem_nome = _chat(contact={"name": None, "status": "novo"})
    assert copilot_chat.system_prompt(sem_nome).endswith("\n\nContato atual: sem nome. Status: novo.")


def test_chat_secoes_condicionais() -> None:
    req = _chat(
        company_sections=["EMPRESA A", "EMPRESA B"],
        triage_script="Pergunte o nível.",
        materials=[
            {"title": "Preço", "category": "Comercial", "content": "R$ 10"},
            {"title": "Sem", "category": "", "content": "x"},
        ],
        conversation=[{"who": "Lead", "text": "oi"}, {"who": "Atendente", "text": "olá"}],
    )
    sections = copilot_chat.system_prompt(req).split("\n\n")
    assert sections[3:5] == ["EMPRESA A", "EMPRESA B"]
    assert sections[5] == (
        "Roteiro de triagem do workspace (use como referência sobre o que deve ser "
        "perguntado/qualificado):\nPergunte o nível."
    )
    assert sections[6] == "Materiais de referência do workspace:\n### Preço [Comercial]\nR$ 10"
    assert sections[7] == "### Sem\nx"
    assert sections[-1] == "Histórico recente da conversa:\nLead: oi\nAtendente: olá"


def test_chat_mensagens_historico_e_pergunta() -> None:
    req = _chat(history=[{"role": "user", "text": "a"}, {"role": "assistant", "text": "b"}])
    assert copilot_chat.messages(req) == [
        {"role": "user", "parts": [{"text": "a"}]},
        {"role": "model", "parts": [{"text": "b"}]},
        {"role": "user", "parts": [{"text": "E agora?"}]},
    ]


def _suggest(**overrides) -> CopilotSuggestRequest:
    base = {
        **COMMON,
        "contact": {"name": "Ana Lima", "first_name": "Ana", "status": "espera", "is_customer": False},
        "conversation": "[05/12 10:00] Cliente: oi",
        "situation": {
            "queue_label": "em espera",
            "since_label": "agora mesmo",
            "hot": True,
            "attending": False,
            "has_conversation": True,
            "last_is_ours": False,
            "minutes_since_ours": None,
        },
    }
    return CopilotSuggestRequest.model_validate({**base, **overrides})


def test_sugestao_linha_do_contato_sem_telefone() -> None:
    system, _ = copilot_suggest.render(_suggest())
    assert "\n\nContato: Ana Lima. Status no CRM: espera.\n\n" in system
    cliente = _suggest(contact={"name": None, "first_name": None, "status": "novo", "is_customer": True})
    system, _ = copilot_suggest.render(cliente)
    assert "\n\nContato: sem nome. Status no CRM: novo. Já é cliente.\n\n" in system
    assert "Chame a pessoa de" not in system


def test_sugestao_turno_do_usuario() -> None:
    req = _suggest(
        situation={
            "queue_label": "em espera",
            "since_label": "há 2 horas",
            "hot": False,
            "attending": False,
            "has_conversation": True,
            "last_is_ours": True,
            "minutes_since_ours": 130,
        },
        previous=["  primeira  "],
    )
    _, user = copilot_suggest.render(req)
    dyn = user.split("\n\n")
    assert dyn[0] == "Fila do contato: em espera. Última mensagem da conversa: há 2 horas."
    assert dyn[1].startswith("Faz tempo desde a última mensagem")
    assert dyn[2].startswith("SITUAÇÃO: a última mensagem é NOSSA (enviada há 2 horas) e o cliente")
    assert dyn[3].endswith(':\n1. "primeira"')
    assert dyn[4] == "Escreva agora a próxima mensagem para este contato."


def test_str_limit_como_o_laravel() -> None:
    assert str_limit("abc", 3) == "abc"
    assert str_limit("abcd ef", 5) == "abcd..."
    assert str_limit("ação", 3) == "açã..."


def _review(**overrides) -> ReviewRequest:
    base = {
        **COMMON,
        "agent": {
            "name": "Sofia",
            "collect_fields": [{"label": "Nome", "required": True}, {"label": "Idade"}],
        },
        "transcript": "CONVERSA COM: X",
        "max_findings": 3,
    }
    return ReviewRequest.model_validate({**base, **overrides})


def test_revisao_campos_do_agente_e_limite_de_achados() -> None:
    system = review.system_prompt(_review())
    assert "No máximo 3 achados por conversa." in system
    assert "\n\nDADOS A COLETAR: Nome (obrigatório), Idade\n\n" in system
    assert "\n\nOBJETIVO: (vazio)\n\n" in system
    assert "MATERIAIS DO AGENTE" not in system
    com = review.system_prompt(
        _review(
            trained=[{"id": 1, "title": "T", "content": "C"}],
            avoid=["- (já sugerido, aguardando decisão) [roteiro] X"],
        )
    )
    assert com.endswith(
        '"contradicao"):\n### T\nC\n\nNÃO REPITA ESTAS SUGESTÕES:\n- (já sugerido, aguardando decisão) [roteiro] X'
    )


def test_revisao_saida_estruturada() -> None:
    out = review.parse(
        _review(), _result({"veredito": "Bem.", "nota": 9, "achados": [{"tipo": "observacao"}, 3]})
    )
    assert out == {"veredito": "Bem.", "nota": 5, "achados": [{"tipo": "observacao"}]}
    with pytest.raises(ServiceError) as err:
        review.parse(_review(), _result({"veredito": "Bem.", "achados": []}))
    assert err.value.code == "llm_invalid_output"


def test_revisao_known_names_so_no_trace() -> None:
    prepared = review.build(_review(known_names=["Carla Souza"]))
    assert prepared.known_names == ("Carla Souza",)
    assert "Carla" not in prepared.call.system


def test_treino_texto_do_usuario() -> None:
    req = InterpretRequest(**COMMON, observation="Longo.", question="preço?", reply=None, before="Objetivo?")
    assert training_interpret.user_text(req) == (
        "O agente tinha perguntado: «Objetivo?»\nO cliente disse: «preço?»\nObservação da equipe: «Longo.»"
    )


def test_treino_saida_estruturada() -> None:
    req = InterpretRequest(**COMMON, observation="x")
    ok = training_interpret.parse(req, _result({"gatilho": "g", "tipo": "situacao", "orientacao": "o"}))
    assert ok == {"gatilho": "g", "tipo": "situacao", "orientacao": "o"}
    for bad in ({"gatilho": "g", "tipo": "outro", "orientacao": "o"}, {"tipo": "fala", "orientacao": "  "}):
        with pytest.raises(ServiceError) as err:
            training_interpret.parse(req, _result(bad))
        assert err.value.code == "llm_invalid_output"


def test_assistente_prompt_condicional() -> None:
    com = assistant.system_prompt(PromptVars(workspace_name="Loja", company_ours="SOBRE", can_prospect=True))
    sections = com.split("\n\n")
    assert sections[11].startswith("PROSPECÇÃO")
    assert 'se chama "Loja". Nunca' in sections[12]
    assert "são sobre Loja — use" in sections[12]
    assert sections[13] == "SOBRE"
    sem = assistant.system_prompt(PromptVars(workspace_name=None, company_ours=None, can_prospect=False))
    assert "PROSPECÇÃO" not in sem
    assert 'se chama "". Nunca' in sem
    assert "são sobre o workspace — use" in sem
    assert sem.endswith("preencha com update_workspace_profile.")


def test_assistente_configuracao_da_chamada() -> None:
    call = assistant.model_call("s", [{"role": "user", "parts": [{"text": "oi"}]}], [{"name": "x"}])
    body = _client().payload(call)
    assert body["tools"] == [{"functionDeclarations": [{"name": "x"}]}]
    assert body["generationConfig"] == {
        "temperature": 0.2,
        "maxOutputTokens": 8192,
        "thinkingConfig": {"thinkingLevel": "low"},
    }
    sem_ferramentas = _client().payload(assistant.model_call("s", call.contents, []))
    assert "tools" not in sem_ferramentas


def test_assistente_le_chamadas_e_texto() -> None:
    response = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "pensando", "thought": True},
                        {"text": "Vou ver."},
                        {"functionCall": {"name": "list_pipelines"}, "thoughtSignature": "sig"},
                        {"functionCall": {"name": "search_people", "args": {"query": "Ana"}}},
                    ],
                }
            }
        ]
    }
    content, calls, text = assistant.read_candidate(response)
    assert content == response["candidates"][0]["content"]
    assert calls == [
        {"name": "list_pipelines", "args": {}},
        {"name": "search_people", "args": {"query": "Ana"}},
    ]
    assert text == "Vou ver."


def test_assistente_trace_sem_imagem() -> None:
    contents = [
        {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "QUJD"}}, {"text": "oi"}]}
    ]
    out = assistant.trace_contents(contents)
    assert out == [
        {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "bytes": 3}}, {"text": "oi"}]}
    ]
    assert "QUJD" not in json.dumps(out)


def test_campos_obrigatorios_etapa7() -> None:
    with pytest.raises(ValidationError):
        CopilotChatRequest.model_validate({**COMMON, "contact": {"name": "a", "status": "b"}})
    with pytest.raises(ValidationError):
        AssistantTurnRequest.model_validate(
            {"turn_id": "t", "workspace_id": 1, "mode": "on", "prompt_vars": {}, "contents": []}
        )
