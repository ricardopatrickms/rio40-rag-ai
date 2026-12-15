"""Langfuse fora do ar ou lento não muda nada no atendimento (seção 14.8):
criar spans não espera a rede, e o desligamento tem limite de tempo."""

import socket
import threading
import time
import uuid

import pytest
from opentelemetry.sdk.trace import TracerProvider

from kontaty_ai.observability import langfuse as lf_module
from kontaty_ai.settings import get_settings


def _slow_server() -> tuple[str, threading.Event]:
    """Aceita conexões e nunca responde (servidor travado)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    stop = threading.Event()

    def serve() -> None:
        sock.settimeout(0.2)
        held = []
        while not stop.is_set():
            try:
                conn, _ = sock.accept()
                held.append(conn)
            except TimeoutError:
                continue
        for c in held:
            c.close()
        sock.close()

    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{sock.getsockname()[1]}", stop


@pytest.mark.parametrize("target", ["closed", "hanging"])
def test_spans_nao_esperam_o_langfuse(target: str) -> None:
    stop = None
    if target == "closed":
        base_url = "http://127.0.0.1:9"  # porta fechada: conexão recusada
    else:
        base_url, stop = _slow_server()

    client = lf_module.init(
        get_settings(),
        public_key=f"pk-test-{uuid.uuid4()}",
        secret_key="sk-test",
        base_url=base_url,
        tracing_enabled=True,
        tracer_provider=TracerProvider(),
        timeout=1,
        flush_interval=0.05,
    )
    try:
        started = time.perf_counter()
        for i in range(200):
            with client.start_as_current_observation(name=f"turno-{i}", input={"i": i}) as span:
                span.update(output={"ok": True})
        elapsed = time.perf_counter() - started
        # 200 turnos em menos de 1 s: nenhum deles esperou a rede.
        assert elapsed < 1.0, f"criar spans levou {elapsed:.2f}s"

        started = time.perf_counter()
        lf_module.shutdown(timeout=2)
        assert time.perf_counter() - started < 2.5
    finally:
        if stop:
            stop.set()


def test_sem_chaves_o_cliente_fica_desligado_sem_erro() -> None:
    settings = get_settings()
    assert not settings.langfuse_enabled
    client = lf_module.init(settings)
    with client.start_as_current_observation(name="turno", input="x"):
        pass
    assert lf_module.status(settings) == "disabled"
    assert lf_module.flush(timeout=1)
