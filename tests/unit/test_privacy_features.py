"""Privacidade das funcionalidades da etapa 3 no Langfuse (seção 14.6).

O que sairia para o Langfuse é capturado por um exportador em memória (o
mesmo padrão de test_privacy_export.py). Na transcrição, nada do áudio (nem o
base64, nem os bytes) pode sair, só o tipo e o tamanho. No resumo do contato,
nenhum dado pessoal do corpus nem os nomes de `known_names`.

Etapa 4: na indexação só vão ids, contagens e tokens (nunca o texto do
material); na busca a consulta vai mascarada e os resultados só como ids e
scores.
"""

import base64
import hashlib
import json
import uuid

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.knowledge import IndexMaterialRequest, SearchRequest
from kontaty_ai.contracts.v1.media import TranscriptionRequest
from kontaty_ai.contracts.v1.summaries import CompanySummaryRequest, ContactSummaryRequest
from kontaty_ai.features import company_summary, contact_memory, runner, transcription
from kontaty_ai.observability import langfuse as lf_module
from kontaty_ai.rag import indexer
from kontaty_ai.rag import search as search_module
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings
from tests.fake_gemini import FakeEmbeddings, FakeGemini, text_response
from tests.unit.test_masking import LEAKS, PII_CORPUS

AUDIO = b"OggS\x00\x02" + bytes(range(256)) * 40
AUDIO_B64 = base64.b64encode(AUDIO).decode()
COMMON = {"workspace_id": 7, "agent_id": 3, "mode": "shadow", "contact_ref": "contato-42"}


def _exported_text(exporter: InMemorySpanExporter) -> str:
    parts = []
    for span in exporter.get_finished_spans():
        parts.append(span.name)
        for value in (span.attributes or {}).values():
            parts.append(json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
    return "\n".join(parts)


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    client = lf_module.init(
        get_settings(),
        public_key=f"pk-test-{uuid.uuid4()}",
        secret_key="sk-test",
        base_url="http://127.0.0.1:9",
        tracing_enabled=True,
        tracer_provider=TracerProvider(),
        span_exporter=exp,
    )
    yield client, exp
    client.shutdown()


async def test_transcricao_nao_manda_audio_para_o_langfuse(exporter) -> None:
    client, exp = exporter
    fake = FakeGemini(text_response("Oi, meu CPF é 123.456.789-09"))
    req = TranscriptionRequest(**COMMON, audio_base64=AUDIO_B64, mime_type="audio/ogg; codecs=opus")

    out = await runner.run(fake.client(), transcription, req)
    client.flush()

    # O áudio foi para o Gemini...
    assert fake.bodies[0]["contents"][0]["parts"][0]["inlineData"]["data"] == AUDIO_B64
    # ...e o trace tem id, mas nada do áudio.
    assert out["trace_id"] and len(out["trace_id"]) == 32
    exported = _exported_text(exp)
    assert exp.get_finished_spans(), "nenhum span exportado: o teste não testou nada"
    assert AUDIO_B64[:40] not in exported
    assert "OggS" not in exported
    assert "inlineData" not in exported
    assert "audio/ogg" in exported and str(len(AUDIO)) in exported
    # Texto transcrito vai mascarado.
    assert "123.456.789-09" not in exported and "[CPF]" in exported
    # Etiquetas e pseudônimo.
    assert "feature:transcription" in exported and "mode:shadow" in exported and "workspace:7" in exported
    assert "contato-42" not in exported
    assert lf_module.pseudonym(get_settings(), "contact_ref", "contato-42") in exported


async def test_resumo_do_contato_sai_mascarado(exporter) -> None:
    client, exp = exporter
    resumo = "Maria José quer pão. Contato: joao.silva+teste@gmail.com, (11) 98765-4321."
    fake = FakeGemini(text_response(resumo))
    req = ContactSummaryRequest(
        **COMMON,
        previous_summary="Cliente Conceição, CPF 123.456.789-09.",
        messages=[{"at": f"03/11 09:0{i}", "from": "contact", "text": t} for i, t in enumerate(PII_CORPUS)],
        known_names=["Maria José da Conceição"],
    )

    out = await runner.run(fake.client(), contact_memory, req)
    client.flush()

    # A resposta ao Laravel não é mascarada: só o trace.
    assert out["summary"] == resumo
    exported = _exported_text(exp)
    assert exp.get_finished_spans()
    assert "[NOME]" in exported and "[CPF]" in exported
    for leak in LEAKS:
        assert leak not in exported, f"vazou: {leak}"


async def test_erro_do_modelo_marca_o_trace_sem_conteudo(exporter) -> None:
    client, exp = exporter
    fake = FakeGemini(429)
    req = CompanySummaryRequest(**COMMON, kind="lead", name=None, text="CPF 123.456.789-09")
    with pytest.raises(ServiceError):
        await runner.run(fake.client(), company_summary, req)
    client.flush()

    exported = _exported_text(exp)
    assert "llm_rate_limited" in exported
    assert "123.456.789-09" not in exported
    assert "Traceback" not in exported


async def test_langfuse_desligado_devolve_trace_nulo() -> None:
    lf_module.init(get_settings())
    out = await runner.run(
        FakeGemini(text_response("resumo")).client(),
        company_summary,
        CompanySummaryRequest(**COMMON, kind="own", text="site"),
    )
    assert out["trace_id"] is None
    assert out["summary"] == "resumo"
    assert out["prompt_version"] == "company_summary@1"
    assert out["model"] == "gemini-3.5-flash-lite"
    assert len(out["usage"]) == 1


async def test_langfuse_quebrado_nao_muda_a_resposta(monkeypatch) -> None:
    class Broken:
        def start_as_current_observation(self, **_):
            raise RuntimeError("sdk quebrou")

    monkeypatch.setattr(lf_module, "_client", Broken())
    out = await runner.run(
        FakeGemini(text_response("ok")).client(),
        company_summary,
        CompanySummaryRequest(**COMMON, kind="own", text="site"),
    )
    assert out["summary"] == "ok" and out["trace_id"] is None


# Etapa 4: conhecimento --------------------------------------------------------

MATERIAL = (
    "Tabela interna MARCADOR-SIGILOSO-7731: o plano anual custa R$ 1.188 com desconto de 20%. "
    "Falar com Joana Prado pelo joana.prado@empresa.com.br ou (11) 98765-4321."
)


async def test_indexacao_nao_manda_texto_do_material_para_o_langfuse(exporter, store, new_ids) -> None:
    client, exp = exporter
    ws, agent, mat = new_ids(3)
    req = IndexMaterialRequest(
        workspace_id=ws,
        agent_id=agent,
        material_id=mat,
        version=1,
        content_hash=hashlib.sha256(MATERIAL.encode()).hexdigest(),
        title="Preços MARCADOR-TITULO-55",
        category="Planos",
        content=MATERIAL,
        attachment={
            "name": "tabela.pdf",
            "type": "application/pdf",
            "description": "Descrição MARCADOR-ARQUIVO-9",
        },
    )
    fake = FakeEmbeddings()
    out = await indexer.index_material(store, fake.client(), req)
    client.flush()

    assert out["chunk_count"] == 1 and out["trace_id"] and len(out["trace_id"]) == 32
    exported = _exported_text(exp)
    assert exp.get_finished_spans(), "nenhum span exportado: o teste não testou nada"
    for leak in ("MARCADOR", "1.188", "Joana", "joana.prado", "98765", "tabela.pdf", "plano anual"):
        assert leak not in exported, f"vazou: {leak}"
    # Só ids, contagens e tokens.
    assert str(mat) in exported and "knowledge_index" in exported
    assert "feature:knowledge_index" in exported
    assert str(out["usage"][0]["input_tokens"]) in exported
    await store.delete_workspace(ws)


async def test_busca_manda_consulta_mascarada_e_resultados_sem_texto(exporter, store, new_ids) -> None:
    client, exp = exporter
    ws, agent, mat = new_ids(3)
    await indexer.index_material(
        store,
        FakeEmbeddings().client(),
        IndexMaterialRequest(
            workspace_id=ws,
            agent_id=agent,
            material_id=mat,
            version=1,
            content_hash="a" * 64,
            title="Preços",
            content=MATERIAL,
        ),
    )
    client.flush()
    exp.clear()  # só os spans da busca

    req = SearchRequest(
        workspace_id=ws,
        agent_id=agent,
        mode="shadow",
        contact_ref="contato-42",
        query="Meu CPF é 123.456.789-09, quanto custa o plano anual? email maria@gmail.com",
    )
    out = await search_module.search(store, FakeEmbeddings().client(), req)
    client.flush()

    assert out["results"] and out["results"][0]["text"] == MATERIAL  # a resposta não é mascarada
    exported = _exported_text(exp)
    assert exp.get_finished_spans()
    assert "123.456.789-09" not in exported and "[CPF]" in exported
    assert "maria@gmail.com" not in exported and "[EMAIL]" in exported
    assert "quanto custa o plano anual" in exported  # a consulta vai, mascarada
    for leak in ("MARCADOR", "1.188", "Joana", "98765", "Tabela interna"):
        assert leak not in exported, f"vazou: {leak}"
    assert str(mat) in exported and "feature:rag" in exported and "mode:shadow" in exported
    assert "contato-42" not in exported
    await store.delete_workspace(ws)


async def test_erro_do_qdrant_marca_o_trace_sem_conteudo(exporter) -> None:
    client, exp = exporter
    settings = get_settings().model_copy(update={"qdrant_url": "http://127.0.0.1:1", "qdrant_timeout": 1})
    down = KnowledgeStore(settings)
    req = SearchRequest(workspace_id=7, agent_id=3, mode="on", query="CPF 123.456.789-09")
    with pytest.raises(ServiceError):
        await search_module.search(down, FakeEmbeddings().client(), req)
    await down.aclose()
    client.flush()
    exported = _exported_text(exp)
    assert "vector_store_unavailable" in exported
    assert "123.456.789-09" not in exported
