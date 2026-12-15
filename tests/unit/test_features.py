"""Montagem de cada funcionalidade igual ao caminho antigo.

`tests/fixtures/legacy_payloads.json` foi gerado rodando o código PHP do
Laravel com Http::fake (tests/fixtures/gerar_legacy_payloads.php): é o corpo
que o caminho antigo manda ao Gemini. Aqui, a mesma entrada pelo contrato
novo tem de produzir o mesmo corpo, campo por campo.
"""

import base64
import json
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from kontaty_ai.contracts.v1.flows import BranchOption, FlowBranchRequest, FlowComposeRequest
from kontaty_ai.contracts.v1.media import MAX_BYTES, DescriptionRequest, TranscriptionRequest
from kontaty_ai.contracts.v1.summaries import CompanySummaryRequest, ContactSummaryRequest
from kontaty_ai.features import (
    company_summary,
    contact_memory,
    file_description,
    flow_branch,
    flow_compose,
    transcription,
)
from kontaty_ai.llm.gemini import GeminiClient, GenerationResult
from kontaty_ai.settings import get_settings

FIXTURES = json.loads((Path(__file__).parents[1] / "fixtures" / "legacy_payloads.json").read_text())
COMMON = {"workspace_id": 7, "agent_id": None, "mode": "shadow", "contact_ref": "c-abc"}

FEATURES: dict[str, tuple[ModuleType, type]] = {
    "transcription": (transcription, TranscriptionRequest),
    "file_description": (file_description, DescriptionRequest),
    "contact_memory": (contact_memory, ContactSummaryRequest),
    "company_summary": (company_summary, CompanySummaryRequest),
    "flow_branch": (flow_branch, FlowBranchRequest),
    "flow_compose": (flow_compose, FlowComposeRequest),
}


def _payload(module: ModuleType, req) -> dict:
    client = GeminiClient(get_settings().model_copy(update={"gemini_model": "gemini-3.5-flash-lite"}))
    return client.payload(module.build(req).call)


def _result(text: str = "", data: dict | None = None) -> GenerationResult:
    return GenerationResult(text=text, model="m", data=data)


def test_fixtures_cobrem_as_seis_funcionalidades() -> None:
    assert {c["feature"] for c in FIXTURES} == set(FEATURES)


@pytest.mark.parametrize("case", FIXTURES, ids=lambda c: f"{c['feature']}-{c['case']}")
def test_corpo_igual_ao_do_caminho_antigo(case) -> None:
    module, model = FEATURES[case["feature"]]
    req = model.model_validate({**COMMON, **case["input"]})
    assert _payload(module, req) == case["payload"]


# --- Texto dos prompts, palavra por palavra (cópia independente do PHP) ------


def test_prompt_de_transcricao_e_texto_do_usuario() -> None:
    req = TranscriptionRequest(
        **COMMON, audio_base64=base64.b64encode(b"ogg").decode(), mime_type="audio/ogg"
    )
    body = _payload(transcription, req)
    assert body["systemInstruction"]["parts"][0]["text"] == (
        "Você transcreve áudios de WhatsApp em português do Brasil. Devolva só o que foi falado, "
        "palavra por palavra, sem comentar nem resumir. Se não houver fala compreensível, devolva exatamente: [sem fala]"
    )
    assert body["contents"][0]["parts"][1] == {"text": "Transcreva este áudio."}
    assert body["contents"][0]["parts"][0]["inlineData"] == {"mimeType": "audio/ogg", "data": "b2dn"}
    assert body["generationConfig"]["temperature"] == 0


def test_mime_fica_so_com_a_parte_antes_do_ponto_e_virgula() -> None:
    req = TranscriptionRequest(
        **COMMON, audio_base64=base64.b64encode(b"x").decode(), mime_type="audio/ogg; codecs=opus"
    )
    assert req.mime_type == "audio/ogg"
    assert req.size == 1


@pytest.mark.parametrize(
    ("text", "no_speech", "out"),
    [
        ("[sem fala]", True, "[sem fala]"),
        ("  [sem fala]\n", True, "[sem fala]"),
        ("[sem fala] e mais", False, "[sem fala] e mais"),
        ("[Sem fala]", False, "[Sem fala]"),
        ("oi, tudo bem?", False, "oi, tudo bem?"),
    ],
)
def test_no_speech_so_com_a_resposta_exata(text, no_speech, out) -> None:
    assert transcription.parse(None, _result(text)) == {"text": out, "no_speech": no_speech}


def test_transcricao_e_descricao_cortadas_no_limite() -> None:
    assert len(transcription.parse(None, _result("a" * 12_000))["text"]) == 10_000
    assert len(file_description.parse(None, _result("a" * 5000))["text"]) == 4000


def test_resumo_de_empresa_cortado_em_6000() -> None:
    assert len(company_summary.parse(None, _result("b" * 7000))["summary"]) == 6000


def test_resumo_de_contato_cortado_em_4000() -> None:
    assert len(contact_memory.parse(None, _result("c" * 5000))["summary"]) == 4000


# --- Opções do fluxo ----------------------------------------------------------


def test_lista_de_opcoes_com_as_regras_de_rotulo_e_descricao() -> None:
    options = [
        BranchOption(label="Sim", description=""),
        BranchOption(label="Não", description="Não"),
        BranchOption(label="", description="quer saber o preço"),
        BranchOption(label="Talvez", description="pede pra pensar"),
        BranchOption(label="", description=""),
        BranchOption(label=" Depois ", description=None),
    ]
    assert flow_branch.option_list(options) == (
        '1. [Sim] o lead escolheu/quis dizer "Sim"\n'
        '2. [Não] o lead escolheu/quis dizer "Não"\n'
        "3. quer saber o preço\n"
        "4. [Talvez] pede pra pensar\n"
        "5. \n"
        '6. [Depois] o lead escolheu/quis dizer "Depois"'
    )
    assert flow_branch.system_prompt(options[:1]).endswith(
        'Opções:\n1. [Sim] o lead escolheu/quis dizer "Sim"'
    )


def test_texto_do_usuario_do_fluxo() -> None:
    base = {**COMMON, "options": [{"label": "Sim"}]}
    req = FlowBranchRequest(**base, question="  Quer?  ", reply=" sim ")
    assert flow_branch.user_text(req) == 'Mensagem que enviamos: "Quer?"\n\nResposta do lead: " sim "'
    req = FlowBranchRequest(**base, question=None, reply="sim")
    assert flow_branch.user_text(req) == 'Resposta do lead: "sim"'
    req = FlowBranchRequest(**base, question="x" * 2000, reply="sim")
    assert flow_branch.user_text(req) == f'Mensagem que enviamos: "{"x" * 1500}"\n\nResposta do lead: "sim"'


def test_opcoes_de_1_a_20() -> None:
    with pytest.raises(ValidationError):
        FlowBranchRequest(**COMMON, reply="sim", options=[])
    with pytest.raises(ValidationError):
        FlowBranchRequest(**COMMON, reply="sim", options=[{"label": str(i)} for i in range(21)])
    FlowBranchRequest(**COMMON, reply="sim", options=[{"label": str(i)} for i in range(20)])


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"responde_a_pergunta": True, "opcao": 2}, {"responds": True, "option": 2}),
        ({"responde_a_pergunta": True, "opcao": 3}, {"responds": True, "option": 3}),
        ({"responde_a_pergunta": True, "opcao": 4}, {"responds": True, "option": 0}),
        ({"responde_a_pergunta": True, "opcao": -1}, {"responds": True, "option": 0}),
        ({"responde_a_pergunta": True, "opcao": 0}, {"responds": True, "option": 0}),
        ({"responde_a_pergunta": False, "opcao": 1}, {"responds": False, "option": 1}),
        ({"opcao": "2"}, {"responds": True, "option": 2}),
        ({"responde_a_pergunta": None, "opcao": 1.9}, {"responds": True, "option": 1}),
        ({}, {"responds": True, "option": 0}),
    ],
)
def test_saida_do_fluxo_fora_do_intervalo_vira_zero(data, expected) -> None:
    req = FlowBranchRequest(**COMMON, reply="x", options=[{"label": "a"}, {"label": "b"}, {"label": "c"}])
    assert flow_branch.parse(req, _result("{}", data)) == expected


# --- Passo de fluxo -----------------------------------------------------------


def _compose(**overrides) -> FlowComposeRequest:
    data = {
        **COMMON,
        "lead_first_name": "Joana",
        "lead_fields": [],
        "company_sections": [],
        "campaign_context": None,
        "step_instruction": "Pergunte.",
        "history": [],
    }
    return FlowComposeRequest(**(data | overrides))


def test_passo_sem_historico_recebe_a_mensagem_de_abertura() -> None:
    assert flow_compose.messages(_compose()) == [
        {"role": "user", "parts": [{"text": "(início da conversa — escreva a mensagem de abertura)"}]}
    ]


def test_historico_assistant_vira_model() -> None:
    req = _compose(history=[{"role": "assistant", "text": " Oi! "}, {"role": "user", "text": "oi"}])
    assert flow_compose.messages(req) == [
        {"role": "model", "parts": [{"text": "Oi!"}]},
        {"role": "user", "parts": [{"text": "oi"}]},
    ]


def test_secoes_do_passo_na_ordem_do_antigo() -> None:
    req = _compose(
        lead_fields=[{"label": "Cidade", "value": "Recife"}, {"label": "Vazio", "value": " "}],
        company_sections=["EMPRESA A", "EMPRESA B"],
        campaign_context="Oferta",
    )
    assert flow_compose.system_prompt(req) == "\n\n".join(
        [
            "Você é um agente de vendas escrevendo UMA mensagem de WhatsApp para um lead. A mensagem vai direto pro lead, em português do Brasil, curta (2-4 frases), tom humano e natural, sem parecer robô e sem se identificar como IA.",
            "O lead se chama: Joana.",
            "DADOS DO LEAD:\n- Cidade: Recife",
            "EMPRESA A",
            "EMPRESA B",
            "CONTEXTO DA CAMPANHA (produto/oferta):\nOferta",
            "INSTRUÇÃO DESTE PASSO DO FLUXO:\nPergunte.",
            "Não invente preços, prazos ou condições que não estejam no contexto. Responda apenas com o texto da mensagem, sem prefixos nem aspas.",
        ]
    )


def test_historico_ate_20() -> None:
    with pytest.raises(ValidationError):
        _compose(history=[{"role": "user", "text": "x"}] * 21)


# --- Memória do contato e resumo de empresa ----------------------------------


def test_texto_da_memoria_do_contato() -> None:
    req = ContactSummaryRequest(
        **COMMON,
        previous_summary="Quer pão.",
        messages=[
            {"at": "03/11 09:01", "from": "contact", "text": " oi "},
            {"at": "03/11 09:02", "from": "us", "text": "olá"},
        ],
        known_names=["Maria"],
    )
    assert contact_memory.user_text(req) == (
        "Resumo até agora:\nQuer pão.\n\n"
        "Mensagens novas (mais antiga primeiro):\n"
        "[03/11 09:01] Cliente: oi\n"
        "[03/11 09:02] Nós: olá"
    )
    # known_names não entra no prompt, só no mascaramento.
    prepared = contact_memory.build(req)
    assert prepared.known_names == ("Maria",)
    assert "Maria" not in json.dumps(prepared.call.contents)


def test_resumo_vazio_ou_zero_nao_entra() -> None:
    msgs = [{"at": "x", "from": "us", "text": "a"}]
    for previous in (None, "", "0"):
        req = ContactSummaryRequest(**COMMON, previous_summary=previous, messages=msgs)
        assert contact_memory.user_text(req).startswith("Mensagens novas")


def test_memoria_ate_200_mensagens() -> None:
    msg = {"at": "x", "from": "us", "text": "a"}
    with pytest.raises(ValidationError):
        ContactSummaryRequest(**COMMON, messages=[msg] * 201)
    with pytest.raises(ValidationError):
        ContactSummaryRequest(**COMMON, messages=[])


def test_texto_do_resumo_de_empresa() -> None:
    req = CompanySummaryRequest(**COMMON, kind="lead", name="ACME", text="  site  ")
    assert company_summary.user_text(req) == "Nome da empresa: ACME\n\nTexto colado:\nsite"
    req = CompanySummaryRequest(**COMMON, kind="own", name=None, text="site")
    assert company_summary.user_text(req) == "Texto colado:\nsite"
    with pytest.raises(ValidationError):
        CompanySummaryRequest(**COMMON, kind="own", text="x" * 60_001)


# --- Mídia: tamanho e tipo -----------------------------------------------------


def test_midia_acima_de_15_mb_e_recusada() -> None:
    big = base64.b64encode(b"\0" * (MAX_BYTES + 1)).decode()
    with pytest.raises(ValidationError):
        TranscriptionRequest(**COMMON, audio_base64=big, mime_type="audio/ogg")
    ok = base64.b64encode(b"\0" * MAX_BYTES).decode()
    assert TranscriptionRequest(**COMMON, audio_base64=ok, mime_type="audio/ogg").size == MAX_BYTES


@pytest.mark.parametrize("data", ["não é base64!", "abc", ""])
def test_base64_invalido_e_recusado(data) -> None:
    with pytest.raises(ValidationError):
        TranscriptionRequest(**COMMON, audio_base64=data, mime_type="audio/ogg")


@pytest.mark.parametrize(
    ("mime", "ok"), [("image/jpeg", True), ("application/pdf", True), ("text/plain", False)]
)
def test_descricao_so_de_imagem_ou_pdf(mime, ok) -> None:
    data = base64.b64encode(b"x").decode()
    if ok:
        DescriptionRequest(**COMMON, file_base64=data, mime_type=mime)
    else:
        with pytest.raises(ValidationError):
            DescriptionRequest(**COMMON, file_base64=data, mime_type=mime)


def test_campos_comuns_obrigatorios() -> None:
    with pytest.raises(ValidationError):
        CompanySummaryRequest(workspace_id=7, mode="off", kind="own", text="x")
    with pytest.raises(ValidationError):
        CompanySummaryRequest(mode="on", kind="own", text="x")
