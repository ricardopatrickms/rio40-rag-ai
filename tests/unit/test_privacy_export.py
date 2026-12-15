"""Teste que barra vazamento (seção 14.6): o que sairia para o Langfuse é
capturado por um exportador em memória (V13: ele recebe os spans já
mascarados) e não pode conter nenhum dado pessoal do corpus."""

import json
import uuid

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kontaty_ai.observability import langfuse as lf_module
from kontaty_ai.observability.masking import reset_known_names, set_known_names
from kontaty_ai.settings import get_settings
from tests.unit.test_masking import LEAKS, PII_CORPUS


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
    key = f"pk-test-{uuid.uuid4()}"
    client = lf_module.init(
        get_settings(),
        public_key=key,
        secret_key="sk-test",
        base_url="http://127.0.0.1:9",
        tracing_enabled=True,
        tracer_provider=TracerProvider(),
        span_exporter=exp,
    )
    client.test_public_key = key
    token = set_known_names(["Maria José da Conceição"])
    yield client, exp
    reset_known_names(token)
    client.shutdown()


def test_nada_do_corpus_sai_pelo_sdk(exporter) -> None:
    client, exp = exporter
    with client.start_as_current_observation(
        name="turno",
        input={"mensagens": PII_CORPUS},
        metadata={"lead": PII_CORPUS[-1], "contato": PII_CORPUS[3]},
    ) as span:
        span.update(output={"resposta": "Oi Maria, recebi seu e-mail joao.silva+teste@gmail.com"})
        with client.start_as_current_observation(
            name="filho", as_type="generation", input=PII_CORPUS[0]
        ) as gen:
            gen.update(output=PII_CORPUS[5])
    client.flush()

    exported = _exported_text(exp)
    assert exp.get_finished_spans(), "nenhum span exportado: o teste não testou nada"
    assert "[CPF]" in exported
    for leak in LEAKS:
        assert leak not in exported, f"vazou: {leak}"


def test_nada_do_corpus_sai_pela_integracao_langchain(exporter) -> None:
    from langchain_core.runnables import RunnableLambda
    from langfuse.langchain import CallbackHandler

    client, exp = exporter
    chain = RunnableLambda(lambda text: f"Resposta para {text}")
    chain.invoke(
        " ".join(PII_CORPUS), config={"callbacks": [CallbackHandler(public_key=client.test_public_key)]}
    )
    client.flush()

    exported = _exported_text(exp)
    assert exp.get_finished_spans()
    for leak in LEAKS:
        assert leak not in exported, f"vazou: {leak}"


def test_falha_na_mascara_descarta_em_vez_de_enviar_cru(monkeypatch) -> None:
    def broken(**_):
        raise RuntimeError("máscara quebrou")

    monkeypatch.setattr(lf_module, "mask_data", broken)
    monkeypatch.setattr(lf_module, "mask_otel_spans", broken)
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
    with client.start_as_current_observation(name="turno", input=PII_CORPUS[0]):
        pass
    client.flush()
    client.shutdown()

    exported = _exported_text(exp)
    assert "123.456.789-09" not in exported
