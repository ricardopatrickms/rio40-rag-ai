"""Descrição de imagem ou PDF (GeminiService::describeFile)."""

from typing import Any

from kontaty_ai.contracts.v1.media import DescriptionRequest
from kontaty_ai.features.base import Prepared
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import file_description as prompt

FEATURE = "file_description"
PROMPT_VERSION = prompt.VERSION
TEXT_MAX = 4000


def build(req: DescriptionRequest) -> Prepared:
    call = ModelCall(
        system=prompt.SYSTEM,
        contents=[
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": req.mime_type, "data": req.data}},
                    {"text": prompt.USER_TEXT},
                ],
            }
        ],
        temperature=0.1,
    )
    return Prepared(call=call, trace_input={"mime_type": req.mime_type, "bytes": req.size})


def parse(_: DescriptionRequest, result: GenerationResult) -> dict[str, Any]:
    return {"text": result.text.strip()[:TEXT_MAX]}
