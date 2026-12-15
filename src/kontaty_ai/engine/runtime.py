"""Ciclo de vida do turno (contrato 6, seções 2 a 5; planejamento 9.2 a 9.6).

- Idempotência: `ai_turn_requests`. Mesmo `turn_id` com o mesmo corpo devolve
  a resposta gravada sem chamar o Gemini; corpo diferente é 409
  `turn_conflict`. O `scope_token` fica fora do hash (o Laravel emite outro a
  cada tentativa).
- Trava: advisory lock por thread (a mesma chave da limpeza). Ocupada: 409
  `thread_busy`, `retryable`.
- Ponteiro aceito: cada turno parte de `ai_threads.accepted_checkpoint_id` (o
  LangGraph abre um ramo a partir dele). `accept` avança o ponteiro,
  `discard` não mexe. Sem checkpoint aceito (ou ele sumiu do banco): o estado
  nasce do contexto do turno (reidratação, caso D da 9.6).
- Sombra: thread `shadow:` + thread_id, sem `consultar_horarios`, sem
  interrupt (o `book_slot` não roda), e o turno é aceito na hora.
- Simulação: estado efêmero em memória, `state_blob` de entrada e saída.
"""

import hashlib
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import orjson
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.api.security import verify_scope_token
from kontaty_ai.contracts.v1.agent_turns import AgentTurnRequest, ResumeRequest, SimulationRequest
from kontaty_ai.engine import config_loader
from kontaty_ai.engine.config import AgentConfig
from kontaty_ai.engine.decide import SLOT_TOOL
from kontaty_ai.engine.graph import RECURSION_LIMIT, Deps, build_graph, result_payload
from kontaty_ai.engine.state import ensure_fields, public_view, rehydrate
from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.observability.masking import reset_known_names, set_known_names
from kontaty_ai.persistence.locks import try_thread_xact_lock
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient

log = get_logger(__name__)

SHADOW_PREFIX = "shadow:"
_THREAD_WS = re.compile(r"^ws:?(\d+):")
_THREAD_CONTACT = re.compile(r":(?:c|ct:)(\d+)$")


def body_hash(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "scope_token"}
    return hashlib.sha256(orjson.dumps(clean, option=orjson.OPT_SORT_KEYS)).hexdigest()


def _busy() -> ServiceError:
    return ServiceError(409, "thread_busy", "Thread em uso por outro turno", True)


def _scope_mismatch(what: str) -> ServiceError:
    return ServiceError(403, "scope_mismatch", f"Token de escopo não cobre {what}", False)


def check_scope(req: AgentTurnRequest | SimulationRequest) -> dict[str, Any]:
    """Confere o token de escopo contra o turno antes de carregar a thread (9.2)."""
    claims = verify_scope_token(req.scope_token)
    if int(claims.get("workspace_id") or 0) != req.workspace_id:
        raise _scope_mismatch("o workspace")
    if claims.get("agent_id") is not None and int(claims["agent_id"]) != req.agent_id:
        raise _scope_mismatch("o agente")
    if claims.get("turn_id") and req.turn_id and str(claims["turn_id"]) != req.turn_id:
        raise _scope_mismatch("o turno")
    m = _THREAD_WS.match(req.thread_id)
    if m and int(m.group(1)) != req.workspace_id:
        raise _scope_mismatch("a thread")
    c = _THREAD_CONTACT.search(req.thread_id)
    if c and claims.get("contact_id") is not None and int(c.group(1)) != int(claims["contact_id"]):
        raise _scope_mismatch("o contato")
    return claims


def allowed_tools(claims: dict[str, Any], mode: str) -> set[str]:
    tools = {str(t) for t in claims.get("tools") or []}
    if mode != "on" or claims.get("mode") == "shadow":
        # Sombra e simulação nunca alcançam ferramenta que chama terceiros.
        tools.discard(SLOT_TOOL)
    return tools


def _turn_payload(
    req: AgentTurnRequest | SimulationRequest, turn_id: str, mode: str, tools: set[str]
) -> dict[str, Any]:
    data = req.model_dump(mode="json", exclude={"state", "state_blob"})
    data["turn_id"] = turn_id
    data["mode"] = mode
    data["tools"] = sorted(tools)
    return data


def _known_names(req: AgentTurnRequest | SimulationRequest) -> list[str | None]:
    names: list[str | None] = [req.context.contact.name]
    for f in req.context.lead.fields:
        if f.label.strip().lower() == "nome" and f.value:
            names.append(str(f.value))
    return names


class TurnRuntime:
    def __init__(
        self,
        *,
        pool: AsyncConnectionPool | None,
        checkpointer: Any,
        llm: GeminiClient,
        embedder: GeminiEmbedder,
        store: KnowledgeStore,
        laravel: LaravelClient,
    ) -> None:
        self.pool = pool
        self.saver = checkpointer
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.laravel = laravel

    # Banco -----------------------------------------------------------------------

    def _require_db(self) -> AsyncConnectionPool:
        if self.pool is None or self.saver is None:
            raise ServiceError(503, "state_unavailable", "Estado do atendimento indisponível", True)
        return self.pool

    async def _one(self, sql: str, args: tuple[Any, ...]) -> dict[str, Any] | None:
        async with self._require_db().connection() as conn:
            cur = await conn.execute(sql, args)
            return await cur.fetchone()

    async def _exec(self, sql: str, args: tuple[Any, ...]) -> None:
        async with self._require_db().connection() as conn:
            await conn.execute(sql, args)

    @asynccontextmanager
    async def _locked(self, thread_id: str) -> AsyncIterator[None]:
        async with self._require_db().connection() as conn, conn.transaction():
            if not await try_thread_xact_lock(conn, thread_id):
                raise _busy()
            yield

    async def _turn_row(self, turn_id: str) -> dict[str, Any] | None:
        return await self._one("SELECT * FROM ai_turn_requests WHERE turn_id = %s", (turn_id,))

    @staticmethod
    def _replay(row: dict[str, Any], digest: str) -> dict[str, Any]:
        if row["request_hash"] != digest:
            raise ServiceError(409, "turn_conflict", "Mesmo turn_id com outro corpo", False)
        if row["status"] == "running" or row["response"] is None:
            raise _busy()
        return dict(row["response"])

    async def _checkpoint_exists(self, thread_id: str, checkpoint_id: str | None) -> bool:
        if not checkpoint_id:
            return False
        tup = await self.saver.aget_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": "", "checkpoint_id": checkpoint_id}}
        )
        return tup is not None

    # Grafo -----------------------------------------------------------------------

    async def _config(self, turn: dict[str, Any]) -> AgentConfig:
        return await config_loader.load_config(
            self.laravel,
            workspace_id=int(turn["workspace_id"]),
            agent_id=int(turn["agent_id"]),
            version=int(turn["config_version"]),
            scope_token=turn.get("scope_token"),
        )

    def _deps(self, cfg: AgentConfig, turn: dict[str, Any]) -> Deps:
        return Deps(
            llm=self.llm,
            embedder=self.embedder,
            store=self.store,
            laravel=self.laravel,
            cfg=cfg,
            tools=set(turn.get("tools") or []),
            simulate_actions=turn.get("mode") != "on",
        )

    async def _run(
        self,
        graph: Any,
        cfg: AgentConfig,
        turn: dict[str, Any],
        graph_input: Any,
        config: dict[str, Any],
        names: list[str | None],
        saver_config: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Roda o grafo; devolve (resposta, valores do estado final)."""
        started = time.perf_counter()
        token = set_known_names(names)
        try:
            with observe_feature(
                get_settings(),
                feature="agent_turn",
                prompt_version=None,
                model=self.llm.model,
                workspace_id=int(turn["workspace_id"]),
                agent_id=int(turn["agent_id"]),
                mode="shadow" if turn.get("mode") == "shadow" else "on",
                contact_ref=turn.get("contact_ref"),
                # Sem texto do lead aqui: as gerações filhas levam a entrada mascarada.
                trace_input={"messages": len(turn.get("messages") or []), "config_version": cfg.version},
                model_parameters={},
                as_type="agent",
            ) as obs:
                try:
                    await graph.ainvoke(graph_input, config)
                    snap = await graph.aget_state(saver_config)
                    values = dict(snap.values)
                    if snap.next:
                        response = result_payload(
                            cfg, turn, values["thread"], values["work"], "awaiting_actions"
                        )
                    else:
                        response = dict(values["work"]["result"])
                except GraphRecursionError:
                    log.warning("ia_turno_passos_esgotados", workspace_id=turn["workspace_id"])
                    snap = await graph.aget_state(saver_config)
                    values = dict(snap.values)
                    work = dict(values.get("work") or {})
                    work["plan"] = {"kind": "handoff", "reason": "limit:steps", "actions": []}
                    work["reply"] = None
                    response = result_payload(cfg, turn, values.get("thread") or {}, work, "handoff")
                response["checkpoint_id"] = snap.config["configurable"].get("checkpoint_id")
                response["context"] = {
                    **(response.get("context") or {}),
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                }
                obs.finish(
                    output={
                        "status": response["status"],
                        "plan": response["plan"],
                        "llm_calls": response["llm_calls"],
                        # Intenção, estratégia de busca, blocos e documentos com nota,
                        # ferramentas, tokens por etapa e latência. O custo sai das
                        # gerações filhas, que o Langfuse precifica pelo modelo.
                        "context": response["context"],
                    },
                    usage=response["usage"],
                )
                response["trace_id"] = obs.trace_id
        finally:
            reset_known_names(token)
        log.info(
            "ia_turno",
            workspace_id=turn["workspace_id"],
            agent_id=turn["agent_id"],
            mode=turn.get("mode"),
            status=response["status"],
            plan=response["plan"],
            llm_calls=response["llm_calls"],
            total_tokens=sum(u["total_tokens"] for u in response["usage"]),
            rehydrated=bool((values.get("thread") or {}).get("rehydrated")),
            ms=round((time.perf_counter() - started) * 1000),
        )
        return response, values

    # Turno -----------------------------------------------------------------------

    async def run_turn(self, req: AgentTurnRequest) -> dict[str, Any]:
        claims = check_scope(req)
        digest = body_hash(req.model_dump(mode="json"))
        existing = await self._turn_row(req.turn_id)
        if existing is not None:
            return self._replay(existing, digest)

        thread_id = (SHADOW_PREFIX + req.thread_id) if req.mode == "shadow" else req.thread_id
        async with self._locked(thread_id):
            row = await self._one(
                "INSERT INTO ai_turn_requests (turn_id, thread_id, request_hash, status) "
                "VALUES (%s, %s, %s, 'running') ON CONFLICT (turn_id) DO NOTHING RETURNING turn_id",
                (req.turn_id, thread_id, digest),
            )
            if row is None:
                existing = await self._turn_row(req.turn_id)
                if existing is None:
                    raise _busy()
                return self._replay(existing, digest)
            try:
                return await self._run_locked(req, claims, thread_id)
            except BaseException:
                # Falhou: a próxima tentativa com o mesmo turn_id roda de novo.
                await self._exec("DELETE FROM ai_turn_requests WHERE turn_id = %s", (req.turn_id,))
                raise

    async def _run_locked(
        self, req: AgentTurnRequest, claims: dict[str, Any], thread_id: str
    ) -> dict[str, Any]:
        thread_row = await self._one(
            "INSERT INTO ai_threads (thread_id, workspace_id, agent_id, contact_id) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (thread_id) DO UPDATE SET last_activity_at = now() RETURNING *",
            (thread_id, req.workspace_id, req.agent_id, claims.get("contact_id")),
        )
        assert thread_row is not None
        if int(thread_row["workspace_id"]) != req.workspace_id:
            raise _scope_mismatch("a thread")

        tools = allowed_tools(claims, req.mode)
        turn = _turn_payload(req, req.turn_id, req.mode, tools)
        cfg = await self._config(turn)
        graph = build_graph(self._deps(cfg, turn), self.saver)

        accepted = thread_row.get("accepted_checkpoint_id")
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }
        graph_input: dict[str, Any] = {"turn": turn, "work": {}}
        if await self._checkpoint_exists(thread_id, accepted):
            config["configurable"]["checkpoint_id"] = accepted
        else:
            if accepted:
                log.warning("ia_turno_reidratado", workspace_id=req.workspace_id, reason="checkpoint_ausente")
            graph_input["thread"] = rehydrate(cfg, turn["context"], turn["history"])

        response, values = await self._run(
            graph,
            cfg,
            turn,
            graph_input,
            config,
            _known_names(req),
            {"configurable": {"thread_id": thread_id}},
        )
        response["thread_id"] = req.thread_id
        await self._store_turn(req.turn_id, response)
        sensitive = self._has_sensitive(values.get("thread") or {})
        if req.mode == "shadow" and response["status"] != "awaiting_actions":
            # Sombra não passa pelo aceite do Laravel: o estado da sombra segue sozinho.
            await self._exec(
                "UPDATE ai_threads SET accepted_checkpoint_id = %s, accepted_turn_id = %s, pending_turn_id = NULL, "
                "pending_since = NULL, last_activity_at = now(), has_sensitive = has_sensitive OR %s "
                "WHERE thread_id = %s",
                (response["checkpoint_id"], req.turn_id, sensitive, thread_id),
            )
        else:
            await self._exec(
                "UPDATE ai_threads SET pending_turn_id = %s, pending_since = now(), last_activity_at = now(), "
                "has_sensitive = has_sensitive OR %s WHERE thread_id = %s",
                (req.turn_id, sensitive, thread_id),
            )
        return response

    @staticmethod
    def _has_sensitive(thread: dict[str, Any]) -> bool:
        for ikey, fkey in thread.get("sensitive") or []:
            fs = thread.get("fields", {}).get(ikey, {}).get(fkey, {})
            if fs.get("status") == "valid":
                return True
        return False

    async def _store_turn(self, turn_id: str, response: dict[str, Any]) -> None:
        await self._exec(
            "UPDATE ai_turn_requests SET status = %s, response = %s, updated_at = now() WHERE turn_id = %s",
            (
                "awaiting_actions" if response["status"] == "awaiting_actions" else "done",
                Jsonb(response),
                turn_id,
            ),
        )

    # Resume ----------------------------------------------------------------------

    async def resume(self, turn_id: str, req: ResumeRequest) -> dict[str, Any]:
        if req.turn_id and req.turn_id != turn_id:
            raise ServiceError(422, "invalid_request", "turn_id do caminho difere do corpo", False)
        digest = body_hash(req.model_dump(mode="json"))
        row = await self._turn_row(turn_id)
        if row is None or row["response"] is None:
            raise ServiceError(404, "turn_not_found", "Turno não encontrado", False)
        if row.get("resume_hash"):
            if row["resume_hash"] != digest:
                raise ServiceError(409, "turn_conflict", "Resume repetido com outro corpo", False)
            return dict(row["resume_response"])
        if row["status"] != "awaiting_actions":
            raise ServiceError(409, "turn_not_awaiting", "O turno não espera resultado de ação", False)

        thread_id = row["thread_id"]
        checkpoint_id = row["response"].get("checkpoint_id")
        async with self._locked(thread_id):
            row = await self._turn_row(turn_id)
            if row is None or row.get("resume_hash"):
                return self._replay_resume(row, digest)
            saver_cfg = {
                "configurable": {"thread_id": thread_id, "checkpoint_ns": "", "checkpoint_id": checkpoint_id}
            }
            tup = await self.saver.aget_tuple(saver_cfg)
            if tup is None:
                raise ServiceError(409, "turn_expired", "O estado do turno não existe mais", False)
            turn = dict(tup.checkpoint["channel_values"]["turn"])
            cfg = await self._config(turn)
            graph = build_graph(self._deps(cfg, turn), self.saver)
            slots = [s.model_dump() for s in req.context.slots] if req.context.slots is not None else None
            command = Command(resume={"results": [r.model_dump() for r in req.results], "slots": slots})
            response, _ = await self._run(
                graph,
                cfg,
                turn,
                command,
                {
                    "configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id},
                    "recursion_limit": RECURSION_LIMIT,
                },
                [(turn.get("context") or {}).get("contact", {}).get("name")],
                {"configurable": {"thread_id": thread_id}},
            )
            response["thread_id"] = turn["thread_id"]
            if response["status"] == "awaiting_actions":
                # Não deveria acontecer (só uma ação muda a resposta): vira handoff.
                response["status"] = "handoff"
                response["handling"] = "verify_later"
            await self._exec(
                "UPDATE ai_turn_requests SET status = 'done', resume_hash = %s, resume_response = %s, "
                "updated_at = now() WHERE turn_id = %s",
                (digest, Jsonb(response), turn_id),
            )
            return response

    @staticmethod
    def _replay_resume(row: dict[str, Any] | None, digest: str) -> dict[str, Any]:
        if row is None:
            raise ServiceError(404, "turn_not_found", "Turno não encontrado", False)
        if row["resume_hash"] != digest:
            raise ServiceError(409, "turn_conflict", "Resume repetido com outro corpo", False)
        return dict(row["resume_response"])

    # Accept / discard -------------------------------------------------------------

    async def accept(self, turn_id: str, checkpoint_id: str) -> None:
        row = await self._turn_row(turn_id)
        if row is None or row["response"] is None:
            raise ServiceError(404, "turn_not_found", "Turno não encontrado", False)
        if row["status"] == "awaiting_actions":
            raise ServiceError(409, "turn_not_final", "O turno ainda espera o resume", False)
        final = (row.get("resume_response") or row["response"]).get("checkpoint_id")
        if checkpoint_id != final:
            raise ServiceError(409, "checkpoint_mismatch", "checkpoint_id não é o deste turno", False)
        thread_id = row["thread_id"]
        async with self._locked(thread_id):
            thread = await self._one("SELECT * FROM ai_threads WHERE thread_id = %s", (thread_id,))
            if thread is None:
                raise ServiceError(404, "thread_not_found", "Thread não encontrada", False)
            if thread["accepted_turn_id"] == turn_id:
                return
            if thread["pending_turn_id"] != turn_id:
                raise ServiceError(409, "turn_not_pending", "Outro turno já rodou nesta thread", False)
            await self._exec(
                "UPDATE ai_threads SET accepted_checkpoint_id = %s, accepted_turn_id = %s, pending_turn_id = NULL, "
                "pending_since = NULL, last_activity_at = now() WHERE thread_id = %s",
                (checkpoint_id, turn_id, thread_id),
            )

    async def discard(self, turn_id: str) -> None:
        row = await self._turn_row(turn_id)
        if row is None:
            return
        async with self._locked(row["thread_id"]):
            await self._exec(
                "UPDATE ai_threads SET pending_turn_id = NULL, pending_since = NULL "
                "WHERE thread_id = %s AND pending_turn_id = %s",
                (row["thread_id"], turn_id),
            )
            await self._exec(
                "UPDATE ai_turn_requests SET status = 'discarded', updated_at = now() "
                "WHERE turn_id = %s AND status <> 'awaiting_actions'",
                (turn_id,),
            )

    # Threads ---------------------------------------------------------------------

    async def get_thread(self, thread_id: str, workspace_id: int) -> dict[str, Any]:
        row = await self._one("SELECT * FROM ai_threads WHERE thread_id = %s", (thread_id,))
        if row is None or int(row["workspace_id"]) != workspace_id:
            raise ServiceError(404, "thread_not_found", "Thread não encontrada", False)
        state = None
        if row["accepted_checkpoint_id"]:
            tup = await self.saver.aget_tuple(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": "",
                        "checkpoint_id": row["accepted_checkpoint_id"],
                    }
                }
            )
            if tup is not None:
                thread = tup.checkpoint.get("channel_values", {}).get("thread")
                state = public_view(thread) if thread else None
        return {
            "thread_id": thread_id,
            "workspace_id": int(row["workspace_id"]),
            "agent_id": row["agent_id"],
            "accepted_checkpoint_id": row["accepted_checkpoint_id"],
            "accepted_turn_id": row["accepted_turn_id"],
            "pending_turn_id": row["pending_turn_id"],
            "status": row["status"],
            "last_activity_at": row["last_activity_at"].isoformat() if row["last_activity_at"] else None,
            "state": state,
        }

    async def delete_thread(self, thread_id: str, workspace_id: int) -> None:
        """Apaga o estado da thread e da sombra dela (direito de exclusão)."""
        ids = [thread_id, SHADOW_PREFIX + thread_id]
        for tid in ids:
            row = await self._one("SELECT workspace_id FROM ai_threads WHERE thread_id = %s", (tid,))
            if row is not None and int(row["workspace_id"]) != workspace_id:
                raise ServiceError(404, "thread_not_found", "Thread não encontrada", False)
        for tid in ids:
            async with self._locked(tid):
                await self.saver.adelete_thread(tid)
                await self._exec("DELETE FROM ai_threads WHERE thread_id = %s", (tid,))
                await self._exec("DELETE FROM ai_turn_requests WHERE thread_id = %s", (tid,))
        log.info("ia_thread_apagada", workspace_id=workspace_id)

    # Simulação -------------------------------------------------------------------

    async def simulate(self, req: SimulationRequest) -> dict[str, Any]:
        """Estado efêmero, nenhuma ação executada, nenhuma ferramenta de terceiros."""
        claims = check_scope(req)
        turn_id = req.turn_id or f"sim-{uuid.uuid4().hex}"
        turn = _turn_payload(req, turn_id, "simulation", allowed_tools(claims, "simulation"))
        cfg = await self._config(turn)
        saver = InMemorySaver()
        graph = build_graph(self._deps(cfg, turn), saver)
        previous = req.state_blob or req.state
        thread = (
            ensure_fields(cfg, previous) if previous else rehydrate(cfg, turn["context"], turn["history"])
        )
        config = {"configurable": {"thread_id": "simulation"}, "recursion_limit": RECURSION_LIMIT}
        response, values = await self._run(
            graph,
            cfg,
            turn,
            {"turn": turn, "work": {}, "thread": thread},
            config,
            _known_names(req),
            {"configurable": {"thread_id": "simulation"}},
        )
        response["checkpoint_id"] = None
        response["state_blob"] = values.get("thread") or {}
        response.setdefault("debug", {})
        return response
