"""Leitura da config do agente no Laravel, com cache por (agente, versão).

Uma versão nunca muda depois de gravada (contrato 5, seção 1): o cache não
tem prazo, só um teto de entradas. A config é conferida contra o workspace e o
agente do turno antes de ser usada.
"""

from collections import OrderedDict

from pydantic import ValidationError

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.engine.config import AgentConfig
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.tools.laravel import LaravelClient, LaravelError

log = get_logger(__name__)

CACHE_MAX = 512

_cache: OrderedDict[tuple[int, int], AgentConfig] = OrderedDict()


def cached(agent_id: int, version: int) -> AgentConfig | None:
    cfg = _cache.get((agent_id, version))
    if cfg is not None:
        _cache.move_to_end((agent_id, version))
    return cfg


def remember(cfg: AgentConfig) -> None:
    _cache[(cfg.agent_id, cfg.version)] = cfg
    _cache.move_to_end((cfg.agent_id, cfg.version))
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)


def clear() -> None:
    _cache.clear()


async def load_config(
    laravel: LaravelClient, *, workspace_id: int, agent_id: int, version: int, scope_token: str | None
) -> AgentConfig:
    cfg = cached(agent_id, version)
    if cfg is None:
        if not scope_token:
            raise ServiceError(503, "config_unavailable", "Config do agente indisponível", True)
        try:
            data = await laravel.agent_config(agent_id, version, scope_token)
        except LaravelError as exc:
            log.warning("config_do_agente_falhou", agent_id=agent_id, version=version, status=exc.status)
            if exc.status in (401, 403):
                raise ServiceError(
                    401, exc.code or "scope_token_invalid", "Token de escopo recusado", False
                ) from exc
            if exc.status == 404:
                raise ServiceError(
                    422, exc.code or "config_version_not_found", "Config do agente não encontrada", False
                ) from exc
            raise ServiceError(503, "config_unavailable", "Config do agente indisponível", True) from exc
        raw = dict(data.get("config") or {})
        raw.setdefault("version", data.get("version", version))
        try:
            cfg = AgentConfig.model_validate(raw)
        except ValidationError as exc:
            log.error("config_do_agente_invalida", agent_id=agent_id, version=version)
            raise ServiceError(502, "config_invalid", "Config do agente fora do esquema", False) from exc
        if cfg.version != version:
            raise ServiceError(502, "config_invalid", "Versão da config difere da pedida", False)
        remember(cfg)
    if cfg.workspace_id != workspace_id or cfg.agent_id != agent_id:
        raise ServiceError(403, "scope_mismatch", "Config fora do escopo do turno", False)
    return cfg
