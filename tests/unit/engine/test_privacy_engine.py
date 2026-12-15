"""Privacidade do turno no Langfuse (seção 14.6): o que sairia é capturado
por um exportador em memória. O texto do lead passa pela máscara; nomes do
contexto viram [NOME]; o trace do turno não leva texto nenhum."""

import json
import time

import httpx
import jwt

from kontaty_ai.contracts.v1.agent_turns import SimulationRequest
from kontaty_ai.engine import config_loader
from kontaty_ai.engine.runtime import TurnRuntime
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient
from tests.engine_factory import make_cfg, raw_config
from tests.fake_gemini import FakeEmbeddings, FakeGemini, text_response
from tests.unit.test_privacy_features import _exported_text, exporter  # noqa: F401 - fixture

CPF = "529.982.247-25"
EMAIL = "mariana.souza@exemplo.com.br"


def _token() -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "iss": "kontaty-api",
            "aud": "kontaty-ai",
            "iat": now,
            "exp": now + 300,
            "workspace_id": 7,
            "agent_id": 5,
            "tools": [],
        },
        "s" * 40,
        algorithm="HS256",
    )


async def test_turno_nao_manda_dado_pessoal_cru_para_o_langfuse(exporter, store) -> None:  # noqa: F811
    client, exp = exporter
    cfg = make_cfg()
    config_loader.clear()

    def laravel(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"version": cfg.version, "hash": "h", "config": raw_config(cfg)})

    understand = {
        "intent_key": "nenhuma",
        "asked_question": True,
        "needs_material": False,
        "wants_human": False,
        "urgency": False,
        "scheduling_interest": False,
        "suspicious_injection": False,
        "spam": False,
        "values": [],
        "declined": [],
    }
    fake = FakeGemini(
        text_response(json.dumps(understand)),
        text_response(json.dumps({"reply": "Oi, Mariana! Como posso ajudar?", "attachment_id": 0})),
    )
    runtime = TurnRuntime(
        pool=None,
        checkpointer=None,
        llm=fake.client(),
        embedder=FakeEmbeddings().client(),
        # A pergunta do cliente dispara a busca: a consulta também passa pela máscara.
        store=store,
        laravel=LaravelClient(get_settings(), transport=httpx.MockTransport(laravel)),
    )
    req = SimulationRequest(
        thread_id="ws7:a5:c1",
        workspace_id=7,
        agent_id=5,
        contact_ref="contato-42",
        config_version=cfg.version,
        scope_token=_token(),
        messages=[
            {"id": 1, "text": f"Sou a Mariana, meu CPF é {CPF} e o email {EMAIL}. Vocês abrem sábado?"}
        ],
        context={"now": "2026-12-06T10:00:00-03:00", "contact": {"name": "Mariana Souza"}},
    )
    out = await runtime.simulate(req)
    client.flush()
    config_loader.clear()

    assert out["status"] == "replied" and out["trace_id"]
    spans = exp.get_finished_spans()
    names = {s.name for s in spans}
    assert {"agent_turn", "agent_understand", "agent_compose"} <= names
    exported = _exported_text(exp)
    assert CPF not in exported and EMAIL not in exported
    assert "Mariana" not in exported
    # O CPF foi mesmo para o Gemini (o teste não é vazio).
    assert CPF in json.dumps(fake.bodies[0], ensure_ascii=False)
