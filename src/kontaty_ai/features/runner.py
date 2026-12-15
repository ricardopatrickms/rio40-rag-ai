"""Execução de uma funcionalidade: monta, chama o modelo, observa e responde."""

import time
from types import ModuleType
from typing import Any

from kontaty_ai.contracts.v1.common import FeatureRequest
from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.observability.masking import reset_known_names, set_known_names
from kontaty_ai.settings import get_settings

log = get_logger(__name__)


async def run(llm: GeminiClient, feature: ModuleType, req: FeatureRequest) -> dict[str, Any]:
    prepared = feature.build(req)
    started = time.perf_counter()
    token = set_known_names(prepared.known_names)
    try:
        with observe_feature(
            get_settings(),
            feature=feature.FEATURE,
            prompt_version=feature.PROMPT_VERSION,
            model=llm.model,
            workspace_id=req.workspace_id,
            agent_id=req.agent_id,
            mode=req.mode,
            contact_ref=req.contact_ref,
            trace_input=prepared.trace_input,
            model_parameters={
                "temperature": prepared.call.temperature,
                "max_output_tokens": prepared.call.max_output_tokens,
            },
        ) as obs:
            result = await llm.generate(prepared.call)
            fields = feature.parse(req, result)
            obs.finish(output=fields, usage=result.usage)
    finally:
        reset_known_names(token)

    log.info(
        "ia_funcionalidade",
        feature=feature.FEATURE,
        workspace_id=req.workspace_id,
        mode=req.mode,
        calls=len(result.usage),
        total_tokens=sum(u["total_tokens"] for u in result.usage),
        ms=round((time.perf_counter() - started) * 1000),
    )
    return {
        **fields,
        "usage": result.usage,
        "trace_id": obs.trace_id,
        "model": result.model,
        "prompt_version": feature.PROMPT_VERSION,
    }
