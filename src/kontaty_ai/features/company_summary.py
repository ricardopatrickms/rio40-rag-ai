"""Resumo da nossa empresa ou da empresa de um lead (KnowledgeSummarizer)."""

from typing import Any

from kontaty_ai.contracts.v1.common import TEXT_MAX
from kontaty_ai.contracts.v1.summaries import CompanySummaryRequest
from kontaty_ai.features.base import Prepared, php_truthy, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import company_summary as prompt

FEATURE = "company_summary"
PROMPT_VERSION = prompt.VERSION
SUMMARY_MAX = 6000


def user_text(req: CompanySummaryRequest) -> str:
    label = "Nome do workspace" if req.kind == "own" else "Nome da empresa"
    header = f"{label}: {req.name}\n\n" if php_truthy(req.name) else ""
    return header + "Texto colado:\n" + req.text.strip()[:TEXT_MAX]


def build(req: CompanySummaryRequest) -> Prepared:
    text = user_text(req)
    system = prompt.SYSTEM_OWN if req.kind == "own" else prompt.SYSTEM_LEAD
    call = ModelCall(system=system, contents=[text_message(text)], temperature=0.2)
    return Prepared(call=call, trace_input={"kind": req.kind, "text": text})


def parse(_: CompanySummaryRequest, result: GenerationResult) -> dict[str, Any]:
    return {"summary": result.text.strip()[:SUMMARY_MAX]}
