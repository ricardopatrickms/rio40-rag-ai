"""POST /v1/reservations/extract — extrai campos de reserva a partir de texto/arquivo."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from kontaty_ai.contracts.v1.common import FeatureRequest, FeatureResponse, TEXT_MAX
from kontaty_ai.contracts.v1.media import MAX_BYTES, _B64_MAX, _clean_mime, _decoded_size


class ReservationFile(BaseModel):
    nome: str = Field(default="documento", max_length=200)
    mime_type: str = Field(max_length=200)
    file_base64: str = Field(min_length=1, max_length=_B64_MAX)

    @field_validator("mime_type")
    @classmethod
    def _mime(cls, v: str) -> str:
        mime = _clean_mime(v)
        if not (mime.startswith("image/") or mime == "application/pdf"):
            raise ValueError("só imagem ou PDF")
        return mime

    @model_validator(mode="after")
    def _size(self) -> "ReservationFile":
        _decoded_size(self.file_base64)
        return self


class ExtractRequest(FeatureRequest):
    texto: str = Field(default="", max_length=TEXT_MAX)
    voz: bool = False
    hoje: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    lingua: Literal["pt", "en", "es", "fr", "de"] = "pt"
    passeios: list[str] = Field(default_factory=list, max_length=300)
    pontos: list[str] = Field(default_factory=list, max_length=80)
    arquivos: list[ReservationFile] = Field(default_factory=list, max_length=3)

    @field_validator("passeios", "pontos")
    @classmethod
    def _trim_list(cls, items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            s = (item or "").strip()
            if s:
                out.append(s[:120])
        return out

    @model_validator(mode="after")
    def _precisa_conteudo(self) -> "ExtractRequest":
        if not self.texto.strip() and not self.arquivos:
            raise ValueError("informe texto e/ou arquivo")
        # Só valida tamanho do texto (arquivos já checados).
        if len(self.texto.encode("utf-8")) > MAX_BYTES:
            raise ValueError("texto acima do limite")
        return self


class ExtractResponse(FeatureResponse):
    dados: dict[str, Any]
