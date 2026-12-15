"""Observação no Langfuse de uma funcionalidade sem estado (etapa 3).

Uma observação por requisição (`generation`; `embedding` nas rotas de
conhecimento da etapa 4), com:
- tags `feature:<nome>`, `mode:<on|shadow>`, `workspace:<id>`;
- `contact_ref` pseudonimizado de novo com a chave deste serviço (14.6);
- entrada e saída em texto passam pela máscara do SDK (masking.py). Áudio,
  imagem e PDF nunca entram: quem chama manda só o tipo e o tamanho.

Langfuse desligado, fora do ar ou com erro no SDK nunca muda a resposta: toda
chamada ao SDK aqui é protegida, e o `trace_id` volta nulo.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.observability import langfuse as lf
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.settings import Settings

log = get_logger(__name__)

_NO_TRACE = "0" * 32


class FeatureObservation:
    def __init__(self) -> None:
        self.span: Any = None
        self.trace_id: str | None = None

    def finish(self, output: Any, usage: list[dict[str, Any]]) -> None:
        if self.span is None:
            return
        try:
            self.span.update(
                output=output,
                usage_details={
                    "input": sum(u["input_tokens"] for u in usage),
                    "output": sum(u["output_tokens"] for u in usage),
                    "total": sum(u["total_tokens"] for u in usage),
                },
                metadata={"calls": len(usage)},
            )
        except Exception as exc:
            log.warning("langfuse_falha_ao_atualizar", error_type=type(exc).__name__)

    def fail(self, exc: BaseException) -> None:
        if self.span is None:
            return
        code = exc.code if isinstance(exc, ServiceError) else type(exc).__name__
        try:
            self.span.update(level="ERROR", status_message=code)
        except Exception as err:
            log.warning("langfuse_falha_ao_atualizar", error_type=type(err).__name__)


@contextmanager
def observe_feature(
    settings: Settings,
    *,
    feature: str,
    prompt_version: str | None,
    model: str,
    workspace_id: int,
    agent_id: int | None,
    mode: str,
    contact_ref: str | None,
    trace_input: Any,
    model_parameters: dict[str, Any],
    as_type: str = "generation",
    extra_metadata: dict[str, Any] | None = None,
) -> Iterator[FeatureObservation]:
    obs = FeatureObservation()
    stack: list[Any] = []
    client = lf.client()
    if client is not None:
        try:
            from langfuse import propagate_attributes

            span_cm = client.start_as_current_observation(
                name=feature,
                as_type=as_type,
                input=trace_input,
                model=model,
                model_parameters=model_parameters,
                version=prompt_version,
                metadata={
                    "workspace_id": workspace_id,
                    "agent_id": agent_id,
                    "mode": mode,
                    "contact_ref": lf.pseudonym(settings, "contact_ref", contact_ref),
                    "prompt_version": prompt_version,
                    **(extra_metadata or {}),
                },
            )
            obs.span = span_cm.__enter__()
            stack.append(span_cm)
            attrs_cm = propagate_attributes(
                trace_name=feature,
                tags=[f"feature:{feature}", f"mode:{mode}", f"workspace:{workspace_id}"],
                metadata={"workspace_id": str(workspace_id), "feature": feature, "mode": mode},
            )
            attrs_cm.__enter__()
            stack.append(attrs_cm)
            trace_id = getattr(obs.span, "trace_id", None)
            obs.trace_id = trace_id if trace_id and trace_id != _NO_TRACE else None
        except Exception as exc:
            log.warning("langfuse_falha_ao_abrir", feature=feature, error_type=type(exc).__name__)

    try:
        yield obs
    except BaseException as exc:
        obs.fail(exc)
        raise
    finally:
        _close(stack)


def _close(stack: list[Any]) -> None:
    # Fecha sem passar a exceção: o OpenTelemetry gravaria a mensagem e a
    # pilha no span. O erro já foi marcado em `fail` só com o código.
    while stack:
        cm = stack.pop()
        try:
            cm.__exit__(None, None, None)
        except Exception as err:
            log.warning("langfuse_falha_ao_fechar", error_type=type(err).__name__)
