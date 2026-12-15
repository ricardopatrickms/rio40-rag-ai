"""Assistente do /ia e do MCP com function calling de ida e volta (AssistantChat::reply).

Cada rodada é uma chamada ao Gemini. Se o modelo pede ferramentas, o turno
volta ao Laravel com `awaiting_tools` (quem executa é ele) e as `contents`
ficam guardadas, cifradas, até o /resume trazer os resultados. Regras do
contrato (contratos-etapa-7.md §6):

- no máximo 6 rodadas (`MAX_TOOL_ROUNDS` do antigo): na 6ª com pedido de
  ferramenta, responde `replied` com o texto que houver (ou vazio);
- `mode = shadow` faz só a primeira rodada e não guarda nada (o /resume
  de um turno de sombra dá 404);
- uma linha de `usage` por chamada ao modelo, só as da rodada.
"""

import time
import uuid
from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.assistant import (
    AssistantResumeRequest,
    AssistantTurnRequest,
    PromptVars,
)
from kontaty_ai.llm.gemini import GeminiClient, ModelCall
from kontaty_ai.llm.prompts import assistant as prompt
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.persistence.assistant_turns import AssistantTurnStore
from kontaty_ai.settings import get_settings

log = get_logger(__name__)

FEATURE = "assistant"
PROMPT_VERSION = prompt.VERSION
MAX_ROUNDS = 6
# GeminiService::generateWithTools
TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 8192
THINKING_BUDGET = 1024


def not_found() -> ServiceError:
    return ServiceError(404, "assistant_turn_not_found", "Turno do assistente desconhecido ou vencido", False)


def system_prompt(v: PromptVars) -> str:
    sections = list(prompt.SECTIONS)
    if v.can_prospect:
        sections.append(prompt.PROSPECTING)
    sections.append(prompt.context(v.workspace_name))
    # `if ($ours = ...)`: texto vazio ou "0" conta como vazio no PHP.
    if v.company_ours not in (None, "", "0"):
        sections.append(v.company_ours)
    else:
        sections.append(prompt.EMPTY_COMPANY)
    return "\n\n".join(sections)


def model_call(system: str, contents: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelCall:
    return ModelCall(
        system=system,
        contents=contents,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_budget=THINKING_BUDGET,
        function_declarations=tools or None,
    )


def read_candidate(response: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """(conteúdo do modelo como veio, chamadas pedidas, texto) do primeiro candidato.

    O texto junta as partes de texto com "\\n", como o antigo (sem as partes de
    raciocínio e sem as vazias, que o `array_filter` do PHP também tirava).
    """
    candidates = response.get("candidates") or []
    first = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    content = dict(content)
    content.setdefault("role", "model")
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []

    calls: list[dict[str, Any]] = []
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        call = part.get("functionCall")
        if isinstance(call, dict):
            args = call.get("args")
            calls.append(
                {"name": str(call.get("name") or ""), "args": args if isinstance(args, dict) else {}}
            )
        text = part.get("text")
        if isinstance(text, str) and text not in ("", "0") and not part.get("thought"):
            texts.append(text)
    return content, calls, "\n".join(texts).strip()


def trace_contents(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cópia das contents para o Langfuse: imagem nunca vai, só o tipo e o tamanho."""
    out = []
    for content in contents:
        parts = []
        for part in content.get("parts") or []:
            inline = part.get("inlineData") if isinstance(part, dict) else None
            if isinstance(inline, dict):
                data = inline.get("data")
                size = len(data) * 3 // 4 if isinstance(data, str) else 0
                parts.append({"inlineData": {"mimeType": inline.get("mimeType"), "bytes": size}})
            elif isinstance(part, dict) and "thoughtSignature" in part:
                parts.append({k: v for k, v in part.items() if k != "thoughtSignature"})
            else:
                parts.append(part)
        out.append({"role": content.get("role"), "parts": parts})
    return out


async def _round(
    llm: GeminiClient,
    *,
    state: dict[str, Any],
    contents: list[dict[str, Any]],
    round_no: int,
    turn_id: str,
    mode: str,
) -> dict[str, Any]:
    """Uma rodada: chama o modelo e decide entre `replied` e `awaiting_tools`."""
    started = time.perf_counter()
    system = system_prompt(PromptVars.model_validate(state["prompt_vars"]))
    call = model_call(system, contents, state["tools"])
    with observe_feature(
        get_settings(),
        feature=FEATURE,
        prompt_version=PROMPT_VERSION,
        model=llm.model,
        workspace_id=state["workspace_id"],
        agent_id=None,
        mode=mode,
        contact_ref=None,
        trace_input={
            "system": system,
            "contents": trace_contents(contents),
            "tools": [t.get("name") for t in state["tools"] if isinstance(t, dict)],
        },
        model_parameters={"temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS},
        extra_metadata={"turn_id": turn_id, "round": round_no, "user_ref": state.get("user_ref")},
    ) as obs:
        response, usage = await llm.generate_raw(call)
        model_content, calls, text = read_candidate(response)
        if calls and round_no < MAX_ROUNDS:
            pending = [{"call_id": uuid.uuid4().hex, **c} for c in calls]
            out = {"status": "awaiting_tools", "text": text or None, "calls": pending}
        else:
            if calls:
                log.warning("assistente_limite_de_rodadas", turn_id=turn_id, rounds=round_no)
            out = {"status": "replied", "text": text, "calls": []}
        obs.finish(output={**out, "round": round_no}, usage=[usage])

    log.info(
        "ia_assistente_rodada",
        workspace_id=state["workspace_id"],
        mode=mode,
        round=round_no,
        status=out["status"],
        calls=len(out["calls"]),
        total_tokens=usage["total_tokens"],
        ms=round((time.perf_counter() - started) * 1000),
    )
    return {
        **out,
        "round": round_no,
        "model_content": model_content,
        "usage": [usage],
        "trace_id": obs.trace_id,
        "model": llm.model,
    }


def _response(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": r["status"],
        "text": r["text"],
        "calls": r["calls"],
        "round": r["round"],
        "usage": r["usage"],
        "trace_id": r["trace_id"],
        "model": r["model"],
        "prompt_version": PROMPT_VERSION,
    }


def _pending(calls: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"call_id": c["call_id"], "name": c["name"]} for c in calls]


async def start(
    llm: GeminiClient, store: AssistantTurnStore | None, req: AssistantTurnRequest
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "workspace_id": req.workspace_id,
        "user_ref": req.user_ref,
        "prompt_vars": req.prompt_vars.model_dump(),
        "tools": req.tools,
        "contents": req.contents,
    }
    r = await _round(llm, state=state, contents=req.contents, round_no=1, turn_id=req.turn_id, mode=req.mode)

    # Sombra: só a primeira rodada, nada guardado (um /resume dá 404).
    if req.mode == "on" and r["status"] == "awaiting_tools":
        if store is None:
            raise ServiceError(503, "not_configured", "Estado do assistente indisponível", True)
        state["contents"] = [*req.contents, r["model_content"]]
        state["pending"] = _pending(r["calls"])
        await store.save(req.turn_id, req.workspace_id, 1, state)
    return _response(r)


async def resume(
    llm: GeminiClient, store: AssistantTurnStore, turn_id: str, req: AssistantResumeRequest
) -> dict[str, Any]:
    if req.turn_id != turn_id:
        raise ServiceError(422, "invalid_request", "turn_id do corpo diferente do da rota", False)
    loaded = await store.load(turn_id)
    if loaded is None:
        raise not_found()
    round_no, state = loaded

    pending = state.get("pending") or []
    by_id = {p["call_id"]: p for p in pending}
    given = [r.call_id for r in req.results]
    if any(cid not in by_id for cid in given):
        raise ServiceError(422, "invalid_request", "call_id que não estava no pedido", False)
    if len(set(given)) != len(given) or set(given) != set(by_id):
        raise ServiceError(422, "invalid_request", "Resultados não batem com as chamadas pendentes", False)

    results = {r.call_id: r for r in req.results}
    # Respostas na ordem das chamadas, com o nome que o modelo pediu.
    answer = {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": p["name"], "response": results[p["call_id"]].response}}
            for p in pending
        ],
    }
    contents = [*state["contents"], answer]
    r = await _round(llm, state=state, contents=contents, round_no=round_no + 1, turn_id=turn_id, mode="on")

    if r["status"] == "awaiting_tools":
        state["contents"] = [*contents, r["model_content"]]
        state["pending"] = _pending(r["calls"])
        ok = await store.advance(turn_id, round_no, state)
    else:
        ok = await store.finish(turn_id, round_no)
    if not ok:
        # Outro /resume do mesmo turno passou na frente (ou o turno venceu no meio).
        raise ServiceError(409, "assistant_turn_conflict", "Turno do assistente já avançou", False)
    return _response(r)
