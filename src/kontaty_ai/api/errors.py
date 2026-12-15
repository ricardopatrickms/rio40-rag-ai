"""Erro padronizado do serviço: {code, message, retryable}.

O Laravel decide se tenta de novo só pelo `retryable` (AiServiceClient). Por
isso nenhuma mensagem leva conteúdo da requisição: o corpo pode ter texto de
cliente.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from kontaty_ai.observability.logging import get_logger

log = get_logger(__name__)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable


def error_body(code: str, message: str, retryable: bool) -> dict[str, object]:
    return {"code": code, "message": message, "retryable": retryable}


def install(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def _service(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message, exc.retryable), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Só o caminho do campo, nunca o valor recebido.
        fields = [".".join(str(p) for p in e.get("loc", ())) for e in exc.errors()]
        return JSONResponse(
            error_body("invalid_request", "Campos inválidos: " + ", ".join(fields), False), status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        retryable = exc.status_code >= 500 or exc.status_code == 429
        return JSONResponse(
            error_body(f"http_{exc.status_code}", str(exc.detail), retryable), status_code=exc.status_code
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error("erro_inesperado", path=request.url.path, error_type=type(exc).__name__)
        return JSONResponse(error_body("internal", "Erro interno", True), status_code=500)
