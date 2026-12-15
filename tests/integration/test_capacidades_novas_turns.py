"""Fase 4 no turno inteiro (Gemini e Laravel falsos, sem IA de verdade)."""

# ruff: noqa: F811
from tests.integration.test_agent_turns import body, compose, make_api, scope_token, understand  # noqa: F401
from tests.unit.engine.test_capacidades_novas import cfg_full

TOOLS = ("consultar_horarios", "consultar_lead", "buscar_contato", "consultar_pedido")
HISTORY = [{"role": "user", "text": "oi"}, {"role": "assistant", "text": "Oi! Como posso te ajudar?"}]


def turn(api, cfg, text, **kw):
    b = body(text, cfg=cfg, history=HISTORY, **kw)
    b["scope_token"] = scope_token(ws=cfg.workspace_id, agent=cfg.agent_id, turn_id=b["turn_id"], tools=TOOLS)
    return api.turn(b)


def test_atualizacao_e_etapa_declaradas_saem_como_acoes(make_api):
    cfg = cfg_full()
    api = make_api(cfg)
    api.gemini.queue += [
        understand(
            updates=[{"field": "contato_email", "value": "ana@exemplo.com"}],
            move_to_stage="21",
            about_order=False,
        ),
        compose("Anotei seu e-mail, obrigado!"),
    ]
    r = turn(api, cfg, "meu email é ana@exemplo.com, pode mandar a proposta")
    names = [(a["name"], a["args"]) for a in r["actions"]]
    assert ("update_contact", {"field": "email", "value": "ana@exemplo.com"}) in names
    assert ("place_in_pipeline", {"stage_id": 21, "source": "ai"}) in names
    assert all(a["idempotency_key"] for a in r["actions"])


def test_pergunta_sobre_pedido_le_a_loja_e_responde_com_os_dados(make_api):
    cfg = cfg_full()
    api = make_api(cfg)
    api.laravel.orders = [
        {"number": "1043", "date": "01/12/2026", "status": "enviado", "total": 189.9, "items": []}
    ]
    api.gemini.queue += [
        understand(asked_question=True, about_order=True, updates=[], move_to_stage="nenhuma"),
        compose("Seu pedido 1043 já foi enviado!"),
    ]
    r = turn(api, cfg, "cadê meu pedido?")
    assert api.laravel.tool_calls == ["/internal/ai/tools/consultar_pedido"]
    assert r["context"]["tools"] == ["consultar_pedido"]
    system = api.gemini.bodies[-1]["systemInstruction"]["parts"][0]["text"]
    assert "Pedido 1043" in system
    assert r["reply"]["text"] == "Seu pedido 1043 já foi enviado!"


def test_falha_na_leitura_de_pedidos_nao_derruba_o_turno(make_api):
    cfg = cfg_full()
    api = make_api(cfg)
    api.laravel.orders = None
    api.gemini.queue += [
        understand(asked_question=True, about_order=True, updates=[], move_to_stage="nenhuma"),
        compose("Vou verificar com a equipe e já te falo."),
    ]
    r = turn(api, cfg, "cadê meu pedido?")
    assert r["status"] == "replied"
    system = api.gemini.bodies[-1]["systemInstruction"]["parts"][0]["text"]
    assert "não foi possível consultar" in system


def test_conversa_desligada_fora_do_escopo_transfere_sem_resposta(make_api):
    from tests.unit.engine.test_capacidades_novas import CAPS

    cfg = cfg_full(capabilities={**CAPS, "conversation": {"enabled": False}})
    api = make_api(cfg)
    api.gemini.queue += [
        understand(asked_question=True, about_order=False, updates=[], move_to_stage="nenhuma")
    ]
    r = turn(api, cfg, "vocês têm perfume floral?")
    assert r["status"] == "handoff"
    assert r["handoff_reason"] == "out_of_scope"
    assert not (r.get("reply") or {}).get("text")
    assert any(a["name"] == "handoff" for a in r["actions"])
    # Só a leitura da mensagem; nenhuma geração de resposta.
    assert len(api.gemini.bodies) == 1
