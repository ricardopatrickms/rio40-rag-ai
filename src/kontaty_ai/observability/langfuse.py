"""Langfuse Cloud: só observação, nunca no caminho do atendimento (seção 14.8).

- Sem chaves, o cliente fica desligado e o serviço sobe normal (V13).
- Envio em lote numa thread do OpenTelemetry; nada na requisição espera.
- Mascaramento em duas camadas (masking.py). Upload de mídia desligado: ele
  roda antes da máscara do exportador (V11), e mídia nunca vai para lá.
- flush/shutdown do SDK não têm limite de tempo (V13): aqui rodam numa
  thread com limite de 5 s, para o desligamento do container não travar.
"""

import hashlib
import hmac
import os
import threading
from typing import Any

from kontaty_ai.observability.logging import get_logger
from kontaty_ai.observability.masking import mask_data, mask_otel_spans
from kontaty_ai.settings import Settings

log = get_logger(__name__)

_client: Any = None


def init(settings: Settings, **overrides: Any) -> Any:
    """Cria o cliente. `overrides` só nos testes (exportador em memória)."""
    global _client
    # Precisa estar no ambiente antes de o SDK ler (variável do próprio SDK).
    os.environ.setdefault("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    from langfuse import Langfuse

    enabled = settings.langfuse_enabled or bool(overrides)
    kwargs: dict[str, Any] = {
        "public_key": settings.langfuse_public_key or "pk-disabled",
        "secret_key": settings.langfuse_secret_key.get_secret_value() or "sk-disabled",
        "base_url": settings.langfuse_base_url,
        "timeout": settings.langfuse_timeout,
        "tracing_enabled": enabled,
        "mask": mask_data,
        "mask_otel_spans": mask_otel_spans,
        "environment": settings.environment,
    }
    kwargs.update(overrides)
    _client = Langfuse(**kwargs)
    log.info("langfuse_iniciado", enabled=enabled, base_url=settings.langfuse_base_url)
    return _client


def client() -> Any:
    return _client


def status(settings: Settings) -> str:
    """Para o /health/ready: desligado não tira o serviço do ar."""
    return "enabled" if settings.langfuse_enabled and _client is not None else "disabled"


def _bounded(fn_name: str, timeout: float) -> bool:
    if _client is None:
        return True
    worker = threading.Thread(target=getattr(_client, fn_name), daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        log.warning("langfuse_tempo_esgotado", operation=fn_name, timeout_s=timeout)
        return False
    return True


def flush(timeout: float = 5.0) -> bool:
    return _bounded("flush", timeout)


def shutdown(timeout: float = 5.0) -> bool:
    return _bounded("shutdown", timeout)


def pseudonym(settings: Settings, kind: str, value: int | str | None) -> str | None:
    """Contato, lead e conversa vão para o trace como HMAC do id (seção 14.6)."""
    if value is None:
        return None
    key = settings.pseudonym_key.get_secret_value().encode() or b"local-only"
    return hmac.new(key, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()[:24]
