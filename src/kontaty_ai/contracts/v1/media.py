"""POST /v1/media/transcriptions e /v1/media/descriptions."""

import base64
import binascii
import re

from pydantic import Field, PrivateAttr, field_validator, model_validator

from kontaty_ai.contracts.v1.common import FeatureRequest, FeatureResponse

MAX_BYTES = 15 * 1024 * 1024
# Base64 de 15 MB, com folga: barra o corpo gigante antes de decodificar.
_B64_MAX = (MAX_BYTES // 3 + 1) * 4 + 16

_MIME = re.compile(r"^[\w.+-]+/[\w.+-]+$")


def _clean_mime(value: str) -> str:
    """Só a parte antes de `;` (igual ao `explode(';', ...)` do antigo)."""
    mime = value.split(";", 1)[0].strip().lower()
    if not _MIME.match(mime):
        raise ValueError("tipo de arquivo inválido")
    return mime


def _decoded_size(data: str) -> int:
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("base64 inválido") from exc
    if not raw:
        raise ValueError("arquivo vazio")
    if len(raw) > MAX_BYTES:
        raise ValueError("arquivo acima de 15 MB")
    return len(raw)


class _MediaRequest(FeatureRequest):
    mime_type: str = Field(max_length=200)
    _size: int = PrivateAttr(default=0)

    @field_validator("mime_type")
    @classmethod
    def _mime(cls, v: str) -> str:
        return _clean_mime(v)

    @property
    def size(self) -> int:
        """Tamanho em bytes depois de decodificado (o que vai para o trace)."""
        return self._size


class TranscriptionRequest(_MediaRequest):
    audio_base64: str = Field(min_length=1, max_length=_B64_MAX)

    @model_validator(mode="after")
    def _decode(self) -> "TranscriptionRequest":
        self._size = _decoded_size(self.audio_base64)
        return self

    @property
    def data(self) -> str:
        return self.audio_base64


class DescriptionRequest(_MediaRequest):
    file_base64: str = Field(min_length=1, max_length=_B64_MAX)

    @field_validator("mime_type")
    @classmethod
    def _image_or_pdf(cls, v: str) -> str:
        if not (v.startswith("image/") or v == "application/pdf"):
            raise ValueError("só imagem ou PDF")
        return v

    @model_validator(mode="after")
    def _decode(self) -> "DescriptionRequest":
        self._size = _decoded_size(self.file_base64)
        return self

    @property
    def data(self) -> str:
        return self.file_base64


class TranscriptionResponse(FeatureResponse):
    text: str
    no_speech: bool


class DescriptionResponse(FeatureResponse):
    text: str
