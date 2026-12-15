"""Logs estruturados em JSON. Regra: só ids, tamanhos e códigos; nunca texto
de mensagem ou valor de campo. Como rede de segurança, todo valor em texto
passa pela mesma máscara do Langfuse antes de sair."""

import logging
import sys
from typing import Any

import structlog

from kontaty_ai.observability.masking import mask_value


def _mask_event(_: Any, __: str, event: dict[str, Any]) -> dict[str, Any]:
    return {
        k: mask_value(v) if k not in ("event", "level", "timestamp", "logger") else v
        for k, v in event.items()
    }


def configure(level: str = "INFO") -> None:
    logging.basicConfig(stream=sys.stdout, level=level, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _mask_event,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> Any:
    return structlog.get_logger(name)
