"""Transcrição de áudio de WhatsApp (GeminiService::transcribeAudio)."""

from typing import Any

from kontaty_ai.contracts.v1.media import TranscriptionRequest
from kontaty_ai.features.base import Prepared
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import transcription as prompt

FEATURE = "transcription"
PROMPT_VERSION = prompt.VERSION
TEXT_MAX = 10_000


def build(req: TranscriptionRequest) -> Prepared:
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
        temperature=0,
    )
    return Prepared(call=call, trace_input={"mime_type": req.mime_type, "bytes": req.size})


def parse(_: TranscriptionRequest, result: GenerationResult) -> dict[str, Any]:
    text = result.text.strip()
    return {"text": text[:TEXT_MAX], "no_speech": text == prompt.NO_SPEECH}
