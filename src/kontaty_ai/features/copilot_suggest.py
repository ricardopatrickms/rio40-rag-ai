"""Copiloto do atendente: próxima mensagem sugerida (AiChatController::suggest).

Mesmas seções do `renderSuggestPrompt`: a parte estável vai no sistema e a
que muda a cada chamada (fila, tempo, situação, sugestões anteriores) vai no
turno do usuário, para o cache implícito do Gemini aproveitar o prefixo.
"""

import unicodedata
from typing import Any

from kontaty_ai.contracts.v1.copilot import CopilotSuggestRequest
from kontaty_ai.features.base import Prepared, php_trim, php_truthy, text_message
from kontaty_ai.features.copilot_chat import render_materials
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import copilot_suggest as prompt

FEATURE = "copilot_suggest"
PROMPT_VERSION = prompt.VERSION
PREVIOUS_LIMIT = 400


def _width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def str_limit(value: str, limit: int = 100, end: str = "...") -> str:
    """`Str::limit` do Laravel: corta pela largura (mb_strwidth) e põe "..."."""
    if sum(_width(ch) for ch in value) <= limit:
        return value
    out, width = [], 0
    for ch in value:
        width += _width(ch)
        if width > limit:
            break
        out.append(ch)
    return "".join(out).rstrip(" \t\n\r\0\x0b") + end


def _hours(minutes: int) -> int:
    # intdiv do PHP: trunca em direção ao zero.
    return int(minutes / 60)


def render(req: CopilotSuggestRequest) -> tuple[str, str]:
    """(sistema, turno do usuário), na ordem do antigo."""
    c = req.contact
    sit = req.situation
    first_name = c.first_name
    conversation = req.conversation
    summary = req.summary

    rules = prompt.FORM_RULES
    if php_truthy(first_name):
        rules += f" Chame a pessoa de {first_name} só quando for natural — não a cada mensagem."
    sections = [prompt.ROLE, prompt.GOAL, rules]

    dyn = [f"Fila do contato: {sit.queue_label or ''}. Última mensagem da conversa: {sit.since_label}."]
    if sit.has_conversation and (sit.hot or sit.attending):
        dyn.append(prompt.LIVE_CONVERSATION)
    elif sit.has_conversation:
        dyn.append(prompt.OLD_CONVERSATION)
    else:
        dyn.append(prompt.NO_CONVERSATION)

    if sit.last_is_ours:
        minutes = sit.minutes_since_ours
        if minutes is None:
            when = ""
        elif minutes < 60:
            when = f" há {minutes} minutos"
        else:
            when = f" há {_hours(minutes)} horas"
        dyn.append(f"SITUAÇÃO: a última mensagem é NOSSA (enviada{when})" + prompt.FOLLOW_UP_SUFFIX)
    else:
        dyn.append(prompt.CLIENT_LAST)

    if php_truthy(req.company_ours):
        sections.append(str(req.company_ours))
    if php_truthy(req.triage_script):
        sections.append(f"Roteiro de atendimento do workspace:\n{req.triage_script}")
    if req.materials:
        sections.append(
            "Materiais de referência (produtos, políticas, ofertas):\n" + render_materials(req.materials)
        )

    # Sem o telefone, que não sai do Laravel (contratos-etapa-7.md §3).
    name = c.name if php_truthy(c.name) else "sem nome"
    sections.append(
        f"Contato: {name}. Status no CRM: {c.status or ''}." + (" Já é cliente." if c.is_customer else "")
    )
    if php_truthy(req.company_theirs):
        sections.append(str(req.company_theirs))
    if php_truthy(req.lead_references):
        sections.append(str(req.lead_references))
    if req.orders:
        sections.append("Últimas compras:\n" + "\n".join(req.orders))
    if req.pipeline:
        sections.append("Funil:\n" + "\n".join(req.pipeline))
    if php_truthy(summary):
        sections.append(
            "Resumo do histórico deste contato (o que já aconteceu antes das mensagens abaixo):\n"
            + str(summary)
        )
    if conversation != "":
        sections.append(
            f"Mensagens mais recentes (mais antiga primeiro):\n{conversation}"
            if php_truthy(summary)
            else f"Histórico da conversa (mais antigo primeiro):\n{conversation}"
        )
    else:
        sections.append(
            "Não há mensagens novas depois do resumo."
            if php_truthy(summary)
            else "Ainda não há conversa: escreva uma abertura curta e útil."
        )
    if req.previous:
        listing = "\n".join(
            f'{i}. "{str_limit(php_trim(t), PREVIOUS_LIMIT)}"' for i, t in enumerate(req.previous, start=1)
        )
        dyn.append(prompt.PREVIOUS_HEADER + listing)

    dyn.append(prompt.WRITE_NOW)
    return "\n\n".join(sections), "\n\n".join(dyn)


def build(req: CopilotSuggestRequest) -> Prepared:
    system, user = render(req)
    call = ModelCall(system=system, contents=[text_message(user)], temperature=0.6)
    trace_input = {
        "system": system,
        "user": user,
        "knowledge_mode": req.knowledge_mode,
        "materials": len(req.materials),
    }
    names = tuple(n for n in (req.contact.name, req.contact.first_name) if n)
    return Prepared(call=call, trace_input=trace_input, known_names=names)


def parse(_: CopilotSuggestRequest, result: GenerationResult) -> dict[str, Any]:
    # O Laravel ainda tira aspas e rótulos ("Mensagem:") depois.
    return {"text": result.text.strip()}
