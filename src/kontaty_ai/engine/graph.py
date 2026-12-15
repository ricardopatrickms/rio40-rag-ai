"""O grafo do turno (seção 11.3 do planejamento), em LangGraph.

    START → load ─┬─(saudação/despedida, atalho, só eventos)──────────→ validate
                  └─(resto)→ understand (Gemini) ────────────────────→ validate
    validate → decide ─┬→ read_tool → decide            (≤ 2 leituras)
                       ├→ await_actions (interrupt até o /resume)
                       ├→ finish                        (ignore, silent)
                       └→ render_template | retrieve → compose (Gemini)
    render_template / compose → guard ─┬→ finish
                                       ├→ compose        (1 nova geração)
                                       └→ finish         (handoff sem resposta)

Um turno faz 0, 1 ou 2 chamadas de geração (3 com a nova geração do guard).
O estado tem três canais: `thread` (persistente, contrato 6 seção 8), `turn`
(a requisição) e `work` (o que o turno calcula). Os dois últimos são trocados
a cada turno pela entrada.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.engine import capabilities, context, permissions, prompts, templates
from kontaty_ai.engine import context_blocks as cb
from kontaty_ai.engine.config import AgentConfig, IntentField
from kontaty_ai.engine.decide import (
    OUT_OF_SCOPE,
    SLOT_TOOL,
    Signals,
    after_actions,
    apply_turn,
    collecting,
    decide,
    valid_slots,
    validation_context,
)
from kontaty_ai.engine.guard import GuardContext, cited_slots, guard_output
from kontaty_ai.engine.retrieve import (
    QUERY_MAX,
    build_query,
    group_materials,
    observe_retrieval,
    retrieve_many,
)
from kontaty_ai.engine.smalltalk import classify_messages
from kontaty_ai.engine.state import (
    INVALID,
    PENDING,
    VALID,
    active_key,
    clone,
    empty_state,
    ensure_fields,
    field_state,
    remember_reply,
    summary,
)
from kontaty_ai.engine.validators import exact
from kontaty_ai.llm.gemini import GeminiClient, GenerationResult, ModelCall
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient, LaravelError

MAX_GENERATIONS = 3
MAX_READS = 2
RECURSION_LIMIT = 25


class TurnState(TypedDict, total=False):
    thread: dict[str, Any]
    turn: dict[str, Any]
    work: dict[str, Any]


@dataclass
class Deps:
    llm: GeminiClient
    embedder: GeminiEmbedder
    store: KnowledgeStore
    laravel: LaravelClient | None
    cfg: AgentConfig
    # Ferramentas do token de escopo (já sem `consultar_horarios` na sombra).
    tools: set[str] = field(default_factory=set)
    # Sombra e simulação: o `book_slot` não roda de verdade, o grafo segue sem interrupt.
    simulate_actions: bool = False


# Utilidades -----------------------------------------------------------------------


def _texts(turn: dict[str, Any]) -> list[str]:
    return [
        str(m.get("text") or "").strip()
        for m in turn.get("messages") or []
        if str(m.get("text") or "").strip()
    ]


def _situation(cfg: AgentConfig, thread: dict[str, Any]) -> str | None:
    """Onde a conversa está, em uma linha: a intenção em andamento e o dado
    que o atendente pediu por último (para contextualizar a pergunta).

    Só quando o motor sabe: estado reconstruído no primeiro turno (sem
    registro) ou sem pedido registrado fica de fora. A intenção padrão da
    pilha, sozinha, enganaria o modelo.
    """
    from kontaty_ai.engine.state import active_key

    if thread.get("rehydrated") and int(thread.get("turn_count", 0)) == 0:
        return None
    last = thread.get("last_asked") or {}
    intent = cfg.intent(active_key(thread))
    if intent is None or last.get("intent") != intent.key:
        return None
    f = intent.field(str(last.get("field")))
    status = (thread.get("fields", {}).get(intent.key, {}).get(f.key, {}) or {}).get("status") if f else None
    if f is None or status == VALID:
        return None
    return f"em andamento: {intent.name or intent.key}; o atendente pediu: {f.label}"


def _last_assistant(turn: dict[str, Any]) -> str | None:
    for m in reversed(turn.get("history") or []):
        if m.get("role") in ("assistant", "human") and m.get("text"):
            return str(m["text"])
    return None


def _earlier(turn: dict[str, Any], thread: dict[str, Any]) -> list[tuple[str, str]]:
    """Histórico para o `understand` só no primeiro turno de um estado reconstruído.

    Com estado salvo, o que o cliente disse antes já está nos campos; sem ele
    (conversa que vinha do caminho antigo, simulação sem estado), só a última
    mensagem faria o motor perguntar de novo o nome que o cliente já deu.
    """
    if not thread.get("rehydrated") or int(thread.get("turn_count", 0)) > 0:
        return []
    who = {"user": "Cliente", "assistant": "Atendente", "human": "Atendente"}
    lines = [
        (who[m["role"]], str(m.get("text") or "").strip())
        for m in turn.get("history") or []
        if m.get("role") in who and str(m.get("text") or "").strip()
    ]
    if not any(w == "Cliente" for w, _ in lines):
        return []
    return lines[-prompts.HISTORY_MAX :]


def _context(turn: dict[str, Any]) -> dict[str, Any]:
    return turn.get("context") or {}


def _max_tokens(turn: dict[str, Any]) -> int:
    return int(_context(turn).get("max_tokens") or 30_000)


def _step(work: dict[str, Any], name: str) -> dict[str, Any]:
    w = dict(work)
    w["steps"] = [*work.get("steps", []), name]
    return w


def signals(deps: Deps, turn: dict[str, Any], work: dict[str, Any]) -> Signals:
    u = work.get("understanding") or {}
    ctx = _context(turn)
    return Signals(
        has_messages=bool(work.get("texts")),
        text="\n".join(work.get("texts") or []),
        smalltalk=work.get("smalltalk"),
        intent_key=u.get("intent_key"),
        values=dict(work.get("shortcut") or u.get("values") or {}),
        shortcut=bool(work.get("shortcut")),
        declined=list(u.get("declined") or []),
        asked_question=bool(u.get("asked_question")),
        defer_step=bool(u.get("defer_step")),
        needs_material=bool(u.get("needs_material")),
        wants_human=bool(u.get("wants_human")),
        urgency=bool(u.get("urgency")),
        scheduling_interest=bool(u.get("scheduling_interest")),
        about_order=bool(u.get("about_order")),
        suspicious=bool(u.get("suspicious_injection")),
        spam=bool(u.get("spam")),
        qualification=u.get("qualification"),
        qualification_reason=u.get("qualification_reason"),
        first_contact=bool(ctx.get("first_contact")),
        engaged=bool(ctx.get("engaged")),
        now=ctx.get("now"),
        slots=list(work.get("slots") or []),
        limit=work.get("limit"),
        tools_allowed=set(deps.tools),
        reads_left=MAX_READS - int(work.get("reads", 0)),
        tried_tools=list(work.get("tried_tools") or []),
        tool_ok=dict(work.get("tool_ok") or {}),
    )


def apply_events(cfg: AgentConfig, thread: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Entregas e resultados de ações desde o último turno (seção 8.3)."""
    s = clone(thread)
    last = s.get("last_asked") or {}
    for ev in events:
        if ev.get("type") == "delivery" and ev.get("status") == "failed":
            ref = str(ev.get("message_ref") or "")
            if last.get("turn_id") and ref.startswith(f"kt:{last['turn_id']}:") and last.get("field"):
                fs = field_state(s, last["intent"], last["field"])
                fs["asks"] = max(0, int(fs.get("asks", 0)) - 1)
        elif ev.get("type") == "action_result":
            key = str(ev.get("idempotency_key") or "")
            if ":book_slot:" not in key:
                continue
            if ev.get("status") == "succeeded":
                s["booked_at"] = (ev.get("result") or {}).get("booked_at") or s.get("booked_at")
            elif ev.get("status") == "failed":
                # A marcação não aconteceu: a intenção volta para a coleta do horário.
                for intent in cfg.intents:
                    if not intent.is_scheduling:
                        continue
                    if intent.key in s.get("completed", []):
                        s["completed"].remove(intent.key)
                    for f in intent.fields:
                        if f.type == "slot":
                            field_state(s, intent.key, f.key).update({"status": PENDING, "value": None})
                    s["booked_at"] = None
    return s


def _expected_field(cfg: AgentConfig, thread: dict[str, Any]) -> IntentField | None:
    """O campo que a conversa está esperando (o último pedido, ainda pendente)."""
    last = thread.get("last_asked") or {}
    intent = cfg.intent(active_key(thread))
    if intent is None or last.get("intent") != intent.key or intent.key in thread.get("completed", []):
        return None
    f = intent.field(last.get("field") or "")
    if f is None:
        return None
    status = thread.get("fields", {}).get(intent.key, {}).get(f.key, {}).get("status", PENDING)
    return f if status in (PENDING, INVALID) else None


UNDERSTAND_FIELDS_MAX = 8


def _understand_fields(cfg: AgentConfig, thread: dict[str, Any]) -> list[IntentField]:
    """Campos que o `understand` pode extrair: os que faltam na intenção ativa
    primeiro, depois os que faltam nas outras.

    As outras entram sempre: "quero marcar, pode ser a primeira" chega com a
    qualificação ativa e o horário precisa estar na lista para ser lido.
    O dono do valor continua sendo decidido no `apply_turn` (ativa primeiro).
    """
    done = set(thread.get("completed", [])) | set(thread.get("ended", []))
    fields_state = thread.get("fields", {})

    def missing(key: str) -> list[IntentField]:
        intent = cfg.intent(key)
        if intent is None or intent.key in done:
            return []
        fs = fields_state.get(intent.key, {})
        return [f for f in intent.fields if fs.get(f.key, {}).get("status", PENDING) != VALID]

    active = active_key(thread)
    out = missing(active) if active else []
    seen = {f.key for f in out}
    for intent in cfg.intents:
        for f in missing(intent.key):
            if f.key not in seen:
                seen.add(f.key)
                out.append(f)
    return out[:UNDERSTAND_FIELDS_MAX]


def shortcut(
    deps: Deps, turn: dict[str, Any], thread: dict[str, Any], slots: list[dict[str, str]]
) -> dict[str, str] | None:
    """Condição 1 da seção 11.2: botão, ou a mensagem inteira é o valor do campo esperado."""
    if int(thread.get("replies", 0)) == 0:
        return None
    f = _expected_field(deps.cfg, thread)
    if f is None:
        return None
    sig = Signals(now=_context(turn).get("now"), slots=slots)
    ctx = validation_context(f, thread, sig)
    messages = [m for m in turn.get("messages") or [] if (m.get("text") or m.get("button_id"))]
    for m in messages:
        button = m.get("button_id")
        if button and exact(f.type, str(button), ctx) is not None:
            return {f.key: str(button)}
    if len(messages) == 1:
        text = str(messages[0].get("text") or "")
        if text and exact(f.type, text, ctx) is not None:
            return {f.key: text.strip()}
    return None


async def call_model(
    deps: Deps,
    turn: dict[str, Any],
    work: dict[str, Any],
    feature: str,
    version: str,
    call: ModelCall,
    trace_input: Any,
) -> GenerationResult:
    """Uma chamada ao Gemini, observada no Langfuse (com máscara) e somada no consumo do turno."""
    with observe_feature(
        get_settings(),
        feature=feature,
        prompt_version=version,
        model=deps.llm.model,
        workspace_id=int(turn["workspace_id"]),
        agent_id=int(turn["agent_id"]),
        mode="shadow" if turn.get("mode") == "shadow" else "on",
        contact_ref=turn.get("contact_ref"),
        trace_input=trace_input,
        model_parameters={"temperature": call.temperature, "max_output_tokens": call.max_output_tokens},
    ) as obs:
        result = await deps.llm.generate(call)
        obs.finish(output=result.data, usage=result.usage)
    if turn.get("mode") == "simulation" and turn.get("capture_prompts"):
        work["prompts"] = [
            *work.get("prompts", []),
            {
                "step": feature,
                "system": call.system,
                "user": "\n".join(
                    str(part.get("text") or "") for c in call.contents for part in c.get("parts", [])
                ),
                "input_tokens": sum(int(x.get("input_tokens", 0)) for x in result.usage),
            },
        ]
    work["usage"] = [*work.get("usage", []), *result.usage]
    work["gen_calls"] = int(work.get("gen_calls", 0)) + len(result.usage)
    work["tokens"] = int(work.get("tokens", 0)) + sum(u["total_tokens"] for u in result.usage)
    return result


def _budget_exceeded(turn: dict[str, Any], work: dict[str, Any]) -> str | None:
    if int(work.get("gen_calls", 0)) >= MAX_GENERATIONS:
        return "generations"
    if int(work.get("tokens", 0)) >= _max_tokens(turn):
        return "tokens"
    return None


def _assign_keys(turn_id: str, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    out = []
    for a in actions:
        n = counts.get(a["name"], 0)
        counts[a["name"]] = n + 1
        out.append({**a, "idempotency_key": a.get("idempotency_key") or f"{turn_id}:{a['name']}:{n}"})
    return out


# Nós ------------------------------------------------------------------------------


def build_graph(deps: Deps, checkpointer: Any) -> Any:
    cfg = deps.cfg

    async def load(state: TurnState) -> dict[str, Any]:
        turn = state["turn"]
        thread = ensure_fields(cfg, state.get("thread") or empty_state(cfg))
        thread = apply_events(cfg, thread, turn.get("events") or [])
        texts = _texts(turn)
        slots = [
            {"start": str(s.get("start")), "label": str(s.get("label") or "")}
            for s in _context(turn).get("slots") or []
            if s.get("start")
        ]
        work: dict[str, Any] = {
            "steps": ["load"],
            "started": time.time(),
            "texts": texts,
            "smalltalk": classify_messages(texts) if texts else None,
            "slots": slots,
            "usage": [],
            "gen_calls": 0,
            "reads": 0,
            "tokens": 0,
            "tried_tools": [],
            "tool_ok": {},
            "understanding": None,
            "shortcut": None,
            "guard_failures": [],
            "debug": {"blocks": {}},
        }
        buttons = any(m.get("button_id") for m in turn.get("messages") or [])
        if (texts or buttons) and not work["smalltalk"]:
            work["shortcut"] = shortcut(deps, turn, thread, slots)
            if work["shortcut"] and not texts:
                work["texts"] = list(work["shortcut"].values())
        work["route"] = (
            "understand" if texts and not work["smalltalk"] and not work["shortcut"] else "validate"
        )
        return {"thread": thread, "work": work}

    async def understand(state: TurnState) -> dict[str, Any]:
        turn, thread = state["turn"], state["thread"]
        work = _step(state["work"], "understand")
        limit = _budget_exceeded(turn, work)
        if limit:
            work["limit"] = limit
            return {"work": work}
        pending = _understand_fields(cfg, thread)
        criteria = None
        known: list[tuple[str, str]] = []
        for key in thread.get("intent_stack", []):
            i = cfg.intent(key)
            q = i.action("qualify") if i else None
            if q is not None:
                criteria = (
                    str(q.args.get("criteria") or cfg.capabilities.qualification.criteria or "") or None
                )
                fs = thread.get("fields", {}).get(i.key, {})  # type: ignore[union-attr]
                known = [
                    (f.label, str(fs[f.key]["value"]))
                    for f in i.fields  # type: ignore[union-attr]
                    if not f.sensitive and fs.get(f.key, {}).get("status") == VALID
                ]
        inp = prompts.UnderstandInput(
            intents=cfg.intents,
            fields=pending,
            last_assistant=_last_assistant(turn),
            messages=work["texts"],
            slots=valid_slots(thread, Signals(slots=work.get("slots") or [])),
            qualify_criteria=criteria,
            known=known,
            earlier=_earlier(turn, thread),
            situation=_situation(cfg, thread),
            updates=capabilities.update_targets(cfg),
            stages=capabilities.stage_targets(cfg),
            orders=capabilities.orders_enabled(cfg),
        )
        call = prompts.understand_call(inp)
        result = await call_model(
            deps,
            turn,
            work,
            "agent_understand",
            prompts.UNDERSTAND_VERSION,
            call,
            {"system": call.system, "messages": work["texts"]},
        )
        work["understanding"] = prompts.parse_understanding(result.data, inp)
        work["llm_understand"] = True
        return {"work": work}

    async def validate(state: TurnState) -> dict[str, Any]:
        work = _step(state["work"], "validate")
        base, applied = apply_turn(cfg, state["thread"], signals(deps, state["turn"], work))
        # Atualizações e etapa declaradas pelo `understand`, já conferidas (uma vez por turno).
        declared, refused = capabilities.declared_actions(
            cfg, base, work.get("understanding") or {}, _context(state["turn"]).get("now")
        )
        work["declared_actions"] = declared
        if refused:
            work["blocked_actions"] = [*work.get("blocked_actions", []), *refused]
        work["base_thread"] = base
        work["applied"] = applied
        return {"work": work}

    async def decide_node(state: TurnState) -> dict[str, Any]:
        turn = state["turn"]
        work = _step(state["work"], "decide")
        d = decide(cfg, work["base_thread"], signals(deps, turn, work))
        plan = dict(d.plan)
        actions = list(plan.get("actions") or [])
        if plan.get("kind") not in ("silent", "ignore"):
            actions += [dict(a) for a in work.get("declared_actions") or []]
        # O código confere as permissões do agente antes de qualquer ação sair.
        kept, blocked = permissions.filter_actions(cfg, actions)
        if blocked:
            work["blocked_actions"] = [*work.get("blocked_actions", []), *blocked]
        plan["actions"] = _assign_keys(str(turn["turn_id"]), kept)
        work["plan"] = plan
        return {"work": work, "thread": d.state}

    async def read_tool(state: TurnState) -> dict[str, Any]:
        turn = state["turn"]
        work = _step(state["work"], "read_tool")
        tool = work["plan"].get("tool") or ""
        work["reads"] = int(work.get("reads", 0)) + 1
        work["tried_tools"] = [*work.get("tried_tools", []), tool]
        ok = False
        if deps.laravel is not None and tool in deps.tools:
            try:
                data = await deps.laravel.tool(tool, str(turn.get("scope_token") or ""), {})
                ok = True
                if tool == SLOT_TOOL:
                    work["slots"] = [
                        {"start": str(s.get("start")), "label": str(s.get("label") or "")}
                        for s in data.get("slots") or []
                        if s.get("start")
                    ]
                if tool == capabilities.ORDERS_TOOL:
                    work["orders"] = [o for o in data.get("orders") or [] if isinstance(o, dict)][:5]
            except LaravelError:
                ok = False
        if tool == capabilities.ORDERS_TOOL and not ok:
            work["orders_failed"] = True
        work["tool_ok"] = {**work.get("tool_ok", {}), tool: ok}
        return {"work": work}

    async def await_actions(state: TurnState) -> dict[str, Any]:
        turn = state["turn"]
        work = _step(state["work"], "await_actions")
        plan = work["plan"]
        pending = [a for a in plan.get("actions", []) if a.get("requires_result")]
        if deps.simulate_actions:
            results = [
                {
                    "idempotency_key": a["idempotency_key"],
                    "status": "succeeded",
                    "result": {"booked_at": a["args"].get("slot_start"), "simulated": True},
                }
                for a in pending
            ]
            new_slots = None
        else:
            value = interrupt({"actions": pending})
            results = list((value or {}).get("results") or [])
            new_slots = (value or {}).get("slots")
            # O consumo de antes do interrupt já saiu na resposta `awaiting_actions`.
            work["usage"] = []
        if new_slots is not None:
            work["slots"] = [
                {"start": str(s.get("start")), "label": str(s.get("label") or "")}
                for s in new_slots
                if s.get("start")
            ]
        d = after_actions(
            cfg, state["thread"], plan, results, work.get("slots") if new_slots is not None else None
        )
        new_plan = dict(d.plan)
        new_plan["actions"] = _assign_keys(str(turn["turn_id"]), new_plan.get("actions") or [])
        work["plan"] = new_plan
        work["resumed"] = True
        # Valor que deixou de valer (horário ocupado) não sai em `fields`.
        applied = dict(work.get("applied") or {})
        applied["valid"] = [
            v
            for v in applied.get("valid", [])
            if d.state.get("fields", {}).get(v["intent"], {}).get(v["key"], {}).get("status") == VALID
        ]
        work["applied"] = applied
        return {"work": work, "thread": d.state}

    async def retrieve_node(state: TurnState) -> dict[str, Any]:
        """Busca condicional: só roda quando o cliente perguntou algo.

        1. Consultas: as palavras do cliente (original), a pergunta
           contextualizada pelo `understand` (conversa e momento) e as leituras
           alternativas de uma pergunta vaga. Um lote de embeddings, sem
           chamada extra ao modelo de linguagem.
        2. Fusão: cada pedaço uma vez, com a maior nota entre as consultas.
        3. Canais (engine/context.py): conhecimento (fatos) e orientação
           (treinamentos e orientações de assunto do roteiro), cada um com seu
           corte e seu teto.
        4. Suficiência: pergunta que pede informação e nenhum conhecimento
           selecionado → busca complementar mais larga (consulta com a fala do
           atendente e a intenção, mais candidatos, margem maior). Ainda nada:
           a resposta é instruída a não inventar e dizer que vai confirmar.
        """
        turn = state["turn"]
        work = _step(state["work"], "retrieve")
        intent = cfg.intent(work["plan"].get("intent"))
        u = work.get("understanding") or {}
        limits = context.policy(turn.get("knowledge") or {})
        blocks = cfg.blocks
        topical_units = cb.topical(blocks)
        fixed = [cb.render(cb.always(blocks)) if blocks else cfg.persona, cfg.objective]
        needs_facts = bool(u.get("needs_material") or u.get("asked_question"))

        original = "\n".join(t.strip() for t in work["texts"] if t and t.strip())[:QUERY_MAX]
        queries: list[tuple[str, str]] = []
        for label, q in (
            ("original", original),
            ("contextualizada", str(u.get("search_query") or "").strip()),
            *((f"alternativa_{i + 1}", a) for i, a in enumerate(u.get("search_alternatives") or [])),
        ):
            if q and q not in [x for _, x in queries]:
                queries.append((label, q[:QUERY_MAX]))
        complement_query = build_query(work["texts"], _last_assistant(turn), intent.name if intent else None)

        report: dict[str, Any] = {
            "strategy": "knowledge",
            "queries": {label: q[:300] for label, q in queries},
            "attempts": [],
            "documents": [],
            "guidance": [],
            "sent": [],
        }
        errors: list[str] = []
        found: list[tuple[str, list[dict[str, Any]]]] = []
        vectors: dict[str, list[float]] = {}
        usage: list[dict[str, Any]] = []
        unit_vecs: dict[str, list[float]] = {}

        async def search(batch: list[tuple[str, str]], k: int) -> None:
            nonlocal unit_vecs
            got = await retrieve_many(
                deps.store,
                deps.embedder,
                workspace_id=int(turn["workspace_id"]),
                agent_id=int(turn["agent_id"]),
                mode=str(turn.get("mode") or "on"),
                contact_ref=turn.get("contact_ref"),
                queries=batch,
                candidates=k,
            )
            usage.extend(got["usage"])
            if got["error"]:
                errors.append(got["error"])
            found.extend(got["found"])
            vectors.update(got["vectors"])
            if topical_units and got["vectors"] and not unit_vecs:
                try:
                    unit_vecs, extra = await context.unit_vectors(deps.embedder, topical_units)
                    usage.extend(extra)
                except ServiceError as exc:
                    errors.append(f"guidance_failed:{exc.code}")

        def candidates() -> list[dict[str, Any]]:
            out = [
                {
                    "kind": "material",
                    "ref": f"{c['material_id']}:{c.get('chunk_id', 0)}",
                    "score": c["score"],
                    "text": c.get("text") or "",
                    "query": c["query"],
                    "chunk": c,
                }
                for c in context.fuse(found)
            ]
            for unit in topical_units:
                if unit["id"] not in unit_vecs or not vectors:
                    continue
                label, score = max(
                    ((lb, context.cosine(v, unit_vecs[unit["id"]])) for lb, v in vectors.items()),
                    key=lambda x: x[1],
                )
                out.append(
                    {
                        "kind": "guidance",
                        "ref": unit["id"],
                        "score": score,
                        "text": unit["text"],
                        "query": label,
                        "unit": unit,
                    }
                )
            return out

        with observe_retrieval(turn, deps.embedder.model, {"queries": report["queries"]}) as obs:
            await search(queries, limits["candidates"])
            pool = candidates()
            included, discarded = context.select_channels(pool, fixed, limits)
            report["attempts"].append(
                {
                    "pass": "principal",
                    "queries": [lb for lb, _ in queries],
                    "candidates": len(pool),
                    "included": len(included),
                }
            )
            has_knowledge = any(c["channel"] == context.KNOWLEDGE for c in included)
            sufficiency = "nao_se_aplica" if not needs_facts else ("suficiente" if has_knowledge else "")
            if needs_facts and not has_knowledge and not errors:
                extra = (
                    [("complementar", complement_query)]
                    if complement_query not in [q for _, q in queries]
                    else []
                )
                report["queries"].update({lb: q[:300] for lb, q in extra})
                await search(extra, limits["candidates"] * context.COMPLEMENT_CANDIDATES_FACTOR)
                pool = candidates()
                included, discarded = context.select_channels(
                    pool, fixed, limits, delta_factor=context.COMPLEMENT_DELTA_FACTOR
                )
                report["attempts"].append(
                    {
                        "pass": "complementar",
                        "queries": [lb for lb, _ in extra],
                        "candidates": len(pool),
                        "included": len(included),
                    }
                )
                has_knowledge = any(c["channel"] == context.KNOWLEDGE for c in included)
                sufficiency = "complementada" if has_knowledge else "insuficiente"
            elif needs_facts and not has_knowledge:
                sufficiency = "insuficiente"

            for c, ok in [*((c, True) for c in included), *((c, False) for c in discarded)]:
                row = {
                    "channel": c.get("channel") or context.channel(c),
                    "score": round(float(c["score"]), 4),
                    "query": c.get("query"),
                    "included": ok,
                    "reason": c.get("reason"),
                }
                if c["kind"] == "material":
                    chunk = c["chunk"]
                    report["documents"].append(
                        {
                            "material_id": chunk["material_id"],
                            "chunk_id": chunk.get("chunk_id", 0),
                            "title": str(chunk.get("title") or "")[:120],
                            **row,
                        }
                    )
                else:
                    report["guidance"].append({"id": c["ref"], **row})
            report["documents"].sort(key=lambda d: -d["score"])
            report["guidance"].sort(key=lambda d: -d["score"])

            knowledge = [
                {**c["chunk"], "text": c["text"]}
                for c in included
                if c["kind"] == "material" and c["channel"] == context.KNOWLEDGE
            ]
            training = [
                {**c["chunk"], "text": c["text"]}
                for c in included
                if c["kind"] == "material" and c["channel"] == context.GUIDANCE
            ]
            work["materials"] = group_materials(knowledge)
            work["training"] = group_materials(training)
            work["topical"] = [c["unit"] for c in included if c["kind"] == "guidance"]
            work["knowledge_missing"] = sufficiency == "insuficiente"
            for name, items in (("conhecimento", work["materials"]), ("orientacao", work["training"])):
                report["sent"] += [
                    {
                        "channel": name,
                        "material_id": m["material_id"],
                        "title": str(m.get("title") or "")[:120],
                        "chars": len(m.get("text") or ""),
                    }
                    for m in items
                ]
            report["sent"] += [
                {"channel": "orientacao", "roteiro": unit["id"], "chars": len(unit["text"])}
                for unit in work["topical"]
            ]
            report["sufficiency"] = sufficiency
            obs.finish(
                output={
                    k: report[k]
                    for k in ("queries", "attempts", "documents", "guidance", "sent", "sufficiency")
                },
                usage=usage,
            )

        work["usage"] = [*work.get("usage", []), *usage]
        work["tokens"] = int(work.get("tokens", 0)) + sum(x["total_tokens"] for x in usage)
        best: dict[int, float] = {}
        for c in [*knowledge, *training]:
            best[c["material_id"]] = max(best.get(c["material_id"], 0.0), float(c["score"]))
        work["retrieval"] = [{"material_id": m, "score": round(sc, 4)} for m, sc in best.items()]
        work["retrieval_error"] = ";".join(errors) or None
        if not included:
            report["strategy"] = "knowledge_empty"
        work["context"] = {**(work.get("context") or {}), **report}
        work["retrieved"] = True
        return {"work": work}

    async def render_template_node(state: TurnState) -> dict[str, Any]:
        turn, thread = state["turn"], state["thread"]
        work = _step(state["work"], "render_template")
        rendered = _render(thread, turn, work)
        if rendered is None:  # não deveria acontecer: a rota já conferiu
            work["route"] = "compose"
            return {"work": work}
        work["reply"] = {
            "text": rendered["text"],
            "attachment_id": None,
            "source": "template",
            "template_key": rendered["template_key"],
        }
        return {"work": work}

    async def compose(state: TurnState) -> dict[str, Any]:
        turn, thread = state["turn"], state["thread"]
        work = _step(state["work"], "compose")
        limit = _budget_exceeded(turn, work)
        if limit:
            work["limit"] = limit
            work["reply"] = None
            work["plan"] = _limit_handoff(turn, work, limit)
            return {"work": work}
        u = work.get("understanding") or {}
        failures = work.get("guard_failures") or []
        inp = prompts.ComposeInput(
            cfg=cfg,
            state=thread,
            plan=work["plan"],
            history=list(turn.get("history") or []),
            messages=work["texts"],
            now=_context(turn).get("now"),
            contact_name=(_context(turn).get("contact") or {}).get("name"),
            slots=work.get("slots") or [],
            materials=work.get("materials") or [],
            needs_material=bool(u.get("needs_material")),
            asked_question=bool(u.get("asked_question")),
            topical=work.get("topical") or [],
            training=work.get("training") or [],
            knowledge_missing=bool(work.get("knowledge_missing")),
            scheduling_interest=bool(u.get("scheduling_interest")),
            correction="; ".join(failures[-1]) if failures else None,
            origin=_context(turn).get("origin") if int(thread.get("replies", 0)) == 0 else None,
            orders=work.get("orders"),
            orders_failed=bool(work.get("orders_failed")),
        )
        call, blocks = prompts.compose_call(inp)
        work["debug"] = {**work.get("debug", {}), "blocks": {k: len(v) for k, v in blocks.items()}}
        work["prompt_blocks"] = list(blocks)
        _, left_out = context.select_history(inp.history, inp.messages)
        work["context"] = {
            "strategy": "none",
            **(work.get("context") or {}),
            "classified": bool(cfg.blocks),
            "moments": prompts.active_moments(inp),
            "blocks": [
                {"name": k, "source": prompts.BLOCK_SOURCES.get(k, "sistema"), "chars": len(v)}
                for k, v in blocks.items()
            ],
            "guidance_ids": [b["id"] for b in prompts.guidance_units(inp)],
            "history_left_out": left_out,
            "prompt_chars": sum(len(v) for v in blocks.values()),
        }
        try:
            result = await call_model(
                deps,
                turn,
                work,
                "agent_compose",
                prompts.COMPOSE_VERSION,
                call,
                {"system": call.system, "messages": call.contents[0]["parts"][0]["text"]},
            )
            data = result.data or {}
        except ServiceError as exc:
            if exc.code != "llm_invalid_output":
                raise
            work["gen_calls"] = int(work.get("gen_calls", 0)) + 2
            data = {}
        att = data.get("attachment_id")
        if isinstance(att, bool) or not isinstance(att, int | float | str):
            att = None
        elif isinstance(att, int | float):
            att = int(att) if int(att) > 0 else None
        asked = data.get("asked_field")
        work["reply"] = {
            "text": (data.get("reply") or "").strip() if isinstance(data.get("reply"), str) else None,
            "attachment_id": att or None,
            "source": "generated",
            "template_key": None,
            # O que o modelo declara ter pedido (None = não declarou).
            "asked_field": asked.strip() if isinstance(asked, str) else None,
        }
        work["generated"] = int(work.get("generated", 0)) + 1
        return {"work": work}

    async def guard(state: TurnState) -> dict[str, Any]:
        turn, thread = state["turn"], state["thread"]
        work = _step(state["work"], "guard")
        reply = work.get("reply")
        if not reply:
            work["route"] = "finish"
            return {"work": work}
        problems = guard_output(
            reply.get("text"), reply.get("attachment_id"), _guard_context(cfg, turn, thread, work)
        )
        if not problems:
            work["route"] = "finish"
            return {"work": work}
        work["guard_failures"] = [*work.get("guard_failures", []), problems]
        if reply.get("source") == "template":
            # Modelo reprovado (ex.: repetido): gera em vez de responder pronto.
            work["template_rejected"] = True
            work["route"] = "compose"
        elif int(work.get("generated", 0)) < 2:
            work["route"] = "compose"
        else:
            work["reply"] = None
            plan = _limit_handoff(turn, work, "guard")
            plan["reason"] = "guard_failed"
            work["plan"] = plan
            work["route"] = "finish"
        return {"work": work}

    async def finish(state: TurnState) -> dict[str, Any]:
        turn = state["turn"]
        work = _step(state["work"], "finish")
        thread = clone(state["thread"])
        plan = work.get("plan") or {}
        reply = work.get("reply")
        if reply and reply.get("text"):
            thread["replies"] = int(thread.get("replies", 0)) + 1
            remember_reply(thread, reply["text"])
            asked = _asked_field(cfg, thread, plan, reply)
            if collecting(plan) and plan.get("intent"):
                thread["last_asked"] = {"intent": plan["intent"], "field": asked} if asked else None
                if asked:
                    fs = field_state(thread, plan["intent"], asked)
                    fs["asks"] = int(fs.get("asks", 0)) + 1
            work["asked_field"] = asked
            said = cited_slots(reply["text"], valid_slots(thread, Signals(slots=work.get("slots") or [])))
            if said:
                mentioned = [x for x in thread.get("slots_mentioned") or [] if x not in said] + said
                thread["slots_mentioned"] = mentioned[-20:]
        if thread.get("last_asked"):
            thread["last_asked"] = {**thread["last_asked"], "turn_id": turn["turn_id"]}
        if work.get("slots") and plan.get("kind") not in ("silent", "ignore"):
            thread["offered_slots"] = [s["start"] for s in work["slots"]]
        work["result"] = result_payload(cfg, turn, thread, work, None)
        return {"work": work, "thread": thread}

    # Rotas ---------------------------------------------------------------------

    def _render(thread: dict[str, Any], turn: dict[str, Any], work: dict[str, Any]) -> dict[str, Any] | None:
        if work.get("template_rejected"):
            return None
        u = work.get("understanding") or {}
        return templates.render_template(
            cfg,
            thread,
            work["plan"],
            slots=work.get("slots") or [],
            acknowledged=bool((work.get("applied") or {}).get("valid")),
            asked_question=bool(u.get("asked_question")),
            first_reply=int(thread.get("replies", 0)) == 0,
        )

    def route_generation(state: TurnState) -> str:
        work, turn, thread = state["work"], state["turn"], state["thread"]
        plan = work.get("plan") or {}
        kind = plan.get("kind")
        if kind in ("silent", "ignore"):
            return "finish"
        if kind == "read_tool":
            return "read_tool"
        if kind == "propose_actions":
            return "await_actions"
        if kind == "handoff" and (
            str(plan.get("reason", "")).startswith("limit:") or plan.get("reason") == OUT_OF_SCOPE
        ):
            return "finish"
        if _render(thread, turn, work) is not None:
            return "render_template"
        u = work.get("understanding") or {}
        if (
            kind in prompts.ANSWER_PLANS
            and (u.get("needs_material") or u.get("asked_question"))
            and not work.get("retrieved")
        ):
            return "retrieve"
        return "compose"

    def route_load(state: TurnState) -> str:
        return state["work"]["route"]

    def route_guard(state: TurnState) -> str:
        return state["work"]["route"]

    g = StateGraph(TurnState)
    g.add_node("load", load)
    g.add_node("understand", understand)
    g.add_node("validate", validate)
    g.add_node("decide", decide_node)
    g.add_node("read_tool", read_tool)
    g.add_node("await_actions", await_actions)
    g.add_node("retrieve", retrieve_node)
    g.add_node("render_template", render_template_node)
    g.add_node("compose", compose)
    g.add_node("guard", guard)
    g.add_node("finish", finish)

    g.add_edge(START, "load")
    g.add_conditional_edges("load", route_load, ["understand", "validate"])
    g.add_edge("understand", "validate")
    g.add_edge("validate", "decide")
    targets = ["read_tool", "await_actions", "finish", "render_template", "retrieve", "compose"]
    g.add_conditional_edges("decide", route_generation, targets)
    g.add_edge("read_tool", "decide")
    g.add_conditional_edges("await_actions", route_generation, targets)
    g.add_edge("retrieve", "compose")
    g.add_conditional_edges(
        "render_template",
        lambda s: "compose" if s["work"].get("route") == "compose" else "guard",
        ["guard", "compose"],
    )
    g.add_conditional_edges(
        "compose",
        lambda s: "finish" if s["work"].get("limit") and not s["work"].get("reply") else "guard",
        ["guard", "finish"],
    )
    g.add_conditional_edges("guard", route_guard, ["compose", "finish"])
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def context_report(work: dict[str, Any], u: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """O que o turno mandou ao modelo e por quê (vai na resposta e no Langfuse).

    Sem texto do cliente nem dos materiais: só nomes, ids, notas e tamanhos.
    """
    usage = list(work.get("usage") or [])
    by_step: dict[str, int] = {}
    steps = [s for s in ("agent_understand", "agent_compose")]
    gens = [x for x in usage if x.get("kind") == "generation"]
    # A primeira geração é o `understand` quando ele rodou; as outras são do `compose`.
    for i, x in enumerate(gens):
        step = steps[0] if i == 0 and work.get("llm_understand") else steps[1]
        by_step[step] = by_step.get(step, 0) + int(x.get("total_tokens", 0))
    embedding = sum(int(x.get("total_tokens", 0)) for x in usage if x.get("kind") == "embedding")
    if embedding:
        by_step["embedding"] = embedding
    return {
        "strategy": "none",
        **(work.get("context") or {}),
        "intent": u.get("intent_key") or plan.get("intent"),
        "plan": plan.get("kind"),
        "tools": list(work.get("tried_tools") or []),
        # Autonomia controlada: o dado que a resposta pediu (declarado e conferido)
        # e as ações que as permissões do agente seguraram.
        "asked_field": work.get("asked_field"),
        "blocked_actions": list(work.get("blocked_actions") or []),
        "tokens_by_step": by_step,
        "tokens_total": sum(int(x.get("total_tokens", 0)) for x in usage),
    }


def _asked_field(
    cfg: AgentConfig, thread: dict[str, Any], plan: dict[str, Any], reply: dict[str, Any]
) -> str | None:
    """O dado que a resposta pediu.

    Resposta pronta (modelo de texto) e plano que manda pedir: o campo do
    plano. Gerada com declaração: o declarado, se for um dado pendente da
    intenção (o código confere); declarou nada ou algo fora: nenhum. Sem
    declaração (resposta antiga ou fora do esquema): o campo do plano, menos no
    `converse`, em que pedir é opcional.
    """
    if not collecting(plan) or not plan.get("intent"):
        return None
    holding = bool(plan.get("hold"))
    field = None if holding else plan.get("field")
    declared = reply.get("asked_field") if reply.get("source") == "generated" else None
    if declared is None:
        return None if holding or plan.get("kind") == "converse" else field
    intent = cfg.intent(plan["intent"])
    if intent is None or not declared:
        return None
    fs = thread.get("fields", {}).get(intent.key, {})
    f = intent.field(declared)
    if f is None or (fs.get(f.key) or {}).get("status", PENDING) not in (PENDING, INVALID):
        return None
    return f.key


def _limit_handoff(turn: dict[str, Any], work: dict[str, Any], limit: str) -> dict[str, Any]:
    plan = dict(work.get("plan") or {})
    sector = None
    for a in plan.get("actions") or []:
        if a.get("name") == "handoff":
            sector = a["args"].get("sector_id")
    plan.update(
        {
            "kind": "handoff",
            "reason": f"limit:{limit}",
            "actions": _assign_keys(
                str(turn["turn_id"]),
                [
                    {
                        "name": "handoff",
                        "args": {"sector_id": sector},
                        "kind": "local",
                        "requires_result": False,
                    }
                ],
            ),
        }
    )
    return plan


def _guard_context(
    cfg: AgentConfig, turn: dict[str, Any], thread: dict[str, Any], work: dict[str, Any]
) -> GuardContext:
    ctx = _context(turn)
    plan = work.get("plan") or {}
    lead_texts = list(work.get("texts") or [])
    lead_texts += [str(m.get("text") or "") for m in turn.get("history") or [] if m.get("role") == "user"]
    lead_texts += [str(f.get("value") or "") for f in (ctx.get("lead") or {}).get("fields") or []]
    contact = ctx.get("contact") or {}
    lead_texts += [str(contact.get("email") or ""), str(contact.get("name") or "")]
    for fields in thread.get("fields", {}).values():
        lead_texts += [str(f.get("value")) for f in fields.values() if f.get("value")]
    # Contatos da própria empresa (persona, objetivo, perfil, materiais) podem ser citados.
    cfg_texts: list[str] = [cfg.persona, cfg.objective, cfg.company_summary]
    materials = [*(work.get("materials") or []), *(work.get("training") or [])]
    cfg_texts += [str(m.get("text") or "") for m in materials]
    # Pedidos lidos da loja: números, datas e valores podem ser citados.
    cfg_texts += [json.dumps(o, ensure_ascii=False) for o in work.get("orders") or []]
    blocks = set(work.get("prompt_blocks") or [])
    attachments = permissions.attachments_allowed(cfg)
    return GuardContext(
        allowed_attachments={
            int(m["material_id"]) for m in materials if m.get("has_attachment") and attachments
        },
        # Os do turno e os já oferecidos: confirmar um horário de antes vale.
        slots=valid_slots(thread, Signals(slots=list(work.get("slots") or []))),
        booked_at=thread.get("booked_at"),
        # Agente que agenda: horário citado é conferido em qualquer plano.
        about_schedule=cfg.has_scheduling
        or "slots" in blocks
        or plan.get("kind") == "confirm_completion"
        and "booked" in plan.get("notes", []),
        lead_texts=lead_texts,
        company_texts=cfg_texts,
        sent_hashes=set(thread.get("sent_reply_hashes") or []),
    )


def _step_name(thread: dict[str, Any], cfg: AgentConfig, plan: dict[str, Any], status: str) -> str:
    if status == "awaiting_actions":
        return "awaiting_action"
    if status == "handoff":
        return "handoff"
    kind = plan.get("kind")
    if collecting(plan):
        return "collecting"
    if kind == "confirm_completion":
        return "done"
    intent = cfg.intent(active_key(thread))
    if intent is not None and intent.fields and intent.key not in thread.get("completed", []):
        return "collecting"
    return "identifying"


def status_for(plan: dict[str, Any], reply: dict[str, Any] | None) -> str:
    kind = plan.get("kind")
    if kind == "silent":
        return "silent"
    if kind == "ignore":
        return "ignored"
    if kind == "handoff" or plan.get("handoff"):
        return "handoff"
    if not reply or not reply.get("text"):
        return "silent"
    return "replied"


def result_payload(
    cfg: AgentConfig, turn: dict[str, Any], thread: dict[str, Any], work: dict[str, Any], status: str | None
) -> dict[str, Any]:
    """O corpo da seção 2.2, menos o que só o runtime sabe (trace e checkpoint)."""
    plan = work.get("plan") or {}
    reply = work.get("reply") if status != "awaiting_actions" else None
    status = status or status_for(plan, reply)
    u = work.get("understanding") or {}
    suspicious = bool(u.get("suspicious_injection"))
    actions = [] if suspicious else list(plan.get("actions") or [])
    if status == "handoff" and not suspicious and not any(a["name"] == "handoff" for a in actions):
        actions = _assign_keys(
            str(turn["turn_id"]),
            [
                *actions,
                {"name": "handoff", "args": {"sector_id": None}, "kind": "local", "requires_result": False},
            ],
        )
    if status == "ignored":
        handling = "ignore"
    elif status == "handoff":
        handling = "verify_later"
    else:
        handling = "reply"
    out_reply = None
    if reply and reply.get("text") and status in ("replied", "handoff"):
        out_reply = {
            "text": reply["text"],
            "attachment_id": reply.get("attachment_id"),
            "source": reply.get("source", "generated"),
            "template_key": reply.get("template_key"),
        }
    applied = work.get("applied") or {}
    fields = [
        {"key": v["key"], "label": v["label"], "value": v["value"], "maps_to": v.get("maps_to")}
        for v in applied.get("valid", [])
    ]
    return {
        "turn_id": turn["turn_id"],
        "thread_id": turn["thread_id"],
        "status": status,
        "reply": out_reply,
        "handling": handling,
        "actions": actions,
        "fields": fields,
        "qualification": {
            "decision": thread.get("qualification") or "indefinido",
            "reason": thread.get("qualification_reason"),
        },
        "state": summary(cfg, thread, _step_name(thread, cfg, plan, status)),
        "retrieval": list(work.get("retrieval") or []),
        "context": context_report(work, u, plan),
        "plan": plan.get("kind"),
        "handoff_reason": plan.get("reason") if status == "handoff" else None,
        "llm_calls": sum(1 for x in work.get("usage", []) if x.get("kind") == "generation"),
        "usage": list(work.get("usage") or []),
        "config_version": cfg.version,
        "debug": {
            "plan": plan.get("kind"),
            "plan_detail": {k: plan.get(k) for k in ("intent", "field", "error", "reason", "notes", "hold")},
            "asked_field": work.get("asked_field"),
            "blocked_actions": list(work.get("blocked_actions") or []),
            "intent_detected": u.get("intent_key"),
            "smalltalk": work.get("smalltalk"),
            "shortcut": bool(work.get("shortcut")),
            "blocks": (work.get("debug") or {}).get("blocks", {}),
            "steps": work.get("steps", []),
            "guard_failures": work.get("guard_failures", []),
            "retrieval_error": work.get("retrieval_error"),
            "suspicious": suspicious,
            "prompts": list(work.get("prompts") or []),
        },
    }
