"""ÚNICA porta para o Qdrant (seção 14.2 do planejamento).

Regras de isolamento, que valem para toda função daqui:
- nenhuma busca, contagem, leitura ou remoção sem filtro de `workspace_id`;
  a busca exige também `agent_id`;
- `workspace_id` e `agent_id` vão no payload como texto: o `is_tenant` de um
  índice inteiro é ignorado pelo Qdrant sem erro (V15);
- todo ponto gravado leva o `workspace_id` de quem pediu, conferido aqui.

Qdrant fora do ar, timeout ou coleção que não pôde ser criada viram
`vector_store_unavailable` (503, retryable).
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException, UnexpectedResponse

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.settings import Settings

log = get_logger(__name__)

# Índices criados antes de qualquer ponto (contrato da etapa 4).
PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType | models.KeywordIndexParams] = {
    "workspace_id": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
    "agent_id": models.PayloadSchemaType.KEYWORD,
    "material_id": models.PayloadSchemaType.INTEGER,
    "material_version": models.PayloadSchemaType.INTEGER,
}

_SCROLL_PAGE = 1000
_STATS_FIELDS = ["agent_id", "material_id", "material_version"]


@dataclass(frozen=True)
class NewPoint:
    id: str
    vector: list[float]
    payload: dict[str, Any]


def _tenant_id(value: int, name: str) -> str:
    # bool é int em Python: True viraria o workspace 1.
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} obrigatório")
    return str(value)


def _match(key: str, value: str | int) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def tenant_conditions(workspace_id: int, agent_id: int | None = None) -> list[models.Condition]:
    """Filtro obrigatório: workspace sempre, agente quando houver."""
    must: list[models.Condition] = [_match("workspace_id", _tenant_id(workspace_id, "workspace_id"))]
    if agent_id is not None:
        must.append(_match("agent_id", _tenant_id(agent_id, "agent_id")))
    return must


class KnowledgeStore:
    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None) -> None:
        self.collection = settings.qdrant_collection
        self.dimensions = settings.embedding_dimensions
        api_key = settings.qdrant_api_key.get_secret_value() or None
        self._client = client or AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=api_key,
            timeout=settings.qdrant_timeout,
            # A versão do servidor é fixa (1.20.3): a conferência faria uma
            # chamada de rede no construtor.
            check_compatibility=False,
        )
        self.ready = False
        self._ensure_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._client.close()

    @asynccontextmanager
    async def _guard(self, operation: str) -> AsyncIterator[None]:
        try:
            yield
        except ServiceError:
            raise
        except (ApiException, httpx.HTTPError, OSError, TimeoutError) as exc:
            status = exc.status_code if isinstance(exc, UnexpectedResponse) else None
            log.error(
                "qdrant_indisponivel", operation=operation, error_type=type(exc).__name__, status=status
            )
            raise ServiceError(
                503, "vector_store_unavailable", "Base de conhecimento indisponível", True
            ) from exc

    # Coleção -------------------------------------------------------------

    async def ensure_collection(self) -> None:
        """Cria a coleção e os índices, se faltarem. Idempotente.

        Roda na subida (sem impedir a subida) e de novo na primeira operação,
        se a da subida falhou. Coleção existente com outro tamanho de vetor
        não é mexida: fica como não pronta e o /health/ready mostra.
        """
        if self.ready:
            return
        async with self._ensure_lock, self._guard("ensure_collection"):
            if self.ready:
                return
            if not await self._client.collection_exists(self.collection):
                try:
                    await self._client.create_collection(
                        self.collection,
                        vectors_config=models.VectorParams(
                            size=self.dimensions, distance=models.Distance.COSINE
                        ),
                        # Sem grafo global: um grafo por empresa (payload_m).
                        hnsw_config=models.HnswConfigDiff(m=0, payload_m=16),
                    )
                    log.info("qdrant_colecao_criada", collection=self.collection)
                except UnexpectedResponse as exc:
                    # Outro worker criou ao mesmo tempo.
                    if exc.status_code != 409:
                        raise

            info = await self._client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors.size if isinstance(vectors, models.VectorParams) else None
            if size != self.dimensions:
                log.error(
                    "qdrant_colecao_incompativel",
                    collection=self.collection,
                    size=size,
                    expected=self.dimensions,
                )
                raise ServiceError(
                    503, "vector_store_unavailable", "Coleção da base de conhecimento incompatível", True
                )

            existing = info.payload_schema or {}
            for name, schema in PAYLOAD_INDEXES.items():
                if name not in existing:
                    await self._client.create_payload_index(
                        self.collection, field_name=name, field_schema=schema, wait=True
                    )
            self.ready = True

    async def status(self) -> dict[str, Any]:
        """Para o /health/ready: tenta preparar a coleção se ainda não está pronta."""
        with suppress(ServiceError):
            await self.ensure_collection()
        return {"collection": self.collection, "ready": self.ready, "dimensions": self.dimensions}

    # Escrita -------------------------------------------------------------

    async def upsert(self, workspace_id: int, points: Sequence[NewPoint]) -> None:
        """Grava os pontos (wait=true). Todos têm de ser do workspace pedido."""
        expected = _tenant_id(workspace_id, "workspace_id")
        for p in points:
            if p.payload.get("workspace_id") != expected or not p.payload.get("agent_id"):
                raise ValueError("ponto sem o workspace ou o agente de quem pediu")
        await self.ensure_collection()
        async with self._guard("upsert"):
            await self._client.upsert(
                self.collection,
                points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points],
                wait=True,
            )

    async def _delete(self, operation: str, must: list[models.Condition], **extra: Any) -> None:
        await self.ensure_collection()
        async with self._guard(operation):
            await self._client.delete(
                self.collection,
                points_selector=models.FilterSelector(filter=models.Filter(must=must, **extra)),
                wait=True,
            )

    async def delete_material(self, workspace_id: int, material_id: int) -> None:
        await self._delete(
            "delete_material", [*tenant_conditions(workspace_id), _match("material_id", material_id)]
        )

    async def delete_material_except(
        self,
        workspace_id: int,
        material_id: int,
        *,
        agent_id: int,
        version: int,
        content_hash: str,
        embedding_model: str,
        chunk_count: int,
    ) -> None:
        """Apaga do material tudo o que não é o conjunto recém-gravado.

        Além das outras versões (o que o contrato pede), pega restos da mesma
        versão: outro agente, outro hash ou pedaço além da contagem nova.
        """
        keep = [
            _match("material_version", version),
            _match("agent_id", _tenant_id(agent_id, "agent_id")),
            _match("content_hash", content_hash),
            _match("embedding_model", embedding_model),
        ]
        should: list[models.Condition] = [models.Filter(must_not=[c]) for c in keep]
        should.append(models.FieldCondition(key="chunk_id", range=models.Range(gte=chunk_count)))
        await self._delete(
            "delete_material_except",
            [*tenant_conditions(workspace_id), _match("material_id", material_id)],
            should=should,
        )

    async def delete_material_version(self, workspace_id: int, material_id: int, version: int) -> None:
        await self._delete(
            "delete_material_version",
            [
                *tenant_conditions(workspace_id),
                _match("material_id", material_id),
                _match("material_version", version),
            ],
        )

    async def delete_agent(self, workspace_id: int, agent_id: int) -> None:
        # Sem o agente, o filtro viraria o do workspace inteiro.
        _tenant_id(agent_id, "agent_id")
        await self._delete("delete_agent", tenant_conditions(workspace_id, agent_id))

    async def delete_workspace(self, workspace_id: int) -> None:
        await self._delete("delete_workspace", tenant_conditions(workspace_id))

    # Leitura -------------------------------------------------------------

    async def _count(self, operation: str, must: list[models.Condition]) -> int:
        await self.ensure_collection()
        async with self._guard(operation):
            result = await self._client.count(
                self.collection, count_filter=models.Filter(must=must), exact=True
            )
        return result.count

    async def count(self, workspace_id: int, agent_id: int | None = None) -> int:
        return await self._count("count", tenant_conditions(workspace_id, agent_id))

    async def count_indexed(
        self,
        workspace_id: int,
        material_id: int,
        *,
        agent_id: int,
        version: int,
        content_hash: str,
        embedding_model: str,
    ) -> int:
        """Pontos já gravados desta versão, deste hash e deste modelo."""
        return await self._count(
            "count_indexed",
            [
                *tenant_conditions(workspace_id, agent_id),
                _match("material_id", material_id),
                _match("material_version", version),
                _match("content_hash", content_hash),
                _match("embedding_model", embedding_model),
            ],
        )

    async def count_newer(self, workspace_id: int, material_id: int, version: int) -> int:
        """Pontos do material com versão maior que a pedida."""
        return await self._count(
            "count_newer",
            [
                *tenant_conditions(workspace_id),
                _match("material_id", material_id),
                models.FieldCondition(key="material_version", range=models.Range(gt=version)),
            ],
        )

    async def search(
        self, workspace_id: int, agent_id: int, vector: list[float], *, limit: int, score_threshold: float
    ) -> list[models.ScoredPoint]:
        """Busca por similaridade, sempre presa ao workspace e ao agente."""
        if agent_id is None:
            raise ValueError("agent_id obrigatório na busca")
        must = tenant_conditions(workspace_id, agent_id)
        await self.ensure_collection()
        async with self._guard("search"):
            response = await self._client.query_points(
                self.collection,
                query=vector,
                query_filter=models.Filter(must=must),
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            )
        return list(response.points)

    async def agent_chunks(self, workspace_id: int, agent_id: int, limit: int = 300) -> list[models.Record]:
        """Todos os pedaços do agente (modo `full` do atendimento, etapa 6), presos ao workspace e ao agente."""
        if agent_id is None:
            raise ValueError("agent_id obrigatório")
        must = tenant_conditions(workspace_id, agent_id)
        await self.ensure_collection()
        out: list[models.Record] = []
        offset: Any = None
        async with self._guard("agent_chunks"):
            while len(out) < limit:
                records, offset = await self._client.scroll(
                    self.collection,
                    scroll_filter=models.Filter(must=must),
                    limit=min(_SCROLL_PAGE, limit - len(out)),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                out.extend(records)
                if offset is None:
                    break
        return out

    async def material_versions(self, workspace_id: int, agent_id: int | None = None) -> list[dict[str, Any]]:
        """Uma linha por (material, versão, agente) com a contagem de pedaços."""
        must = tenant_conditions(workspace_id, agent_id)
        await self.ensure_collection()
        groups: dict[tuple[int, int, str], int] = {}
        offset: Any = None
        async with self._guard("material_versions"):
            while True:
                records, offset = await self._client.scroll(
                    self.collection,
                    scroll_filter=models.Filter(must=must),
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=_STATS_FIELDS,
                    with_vectors=False,
                )
                for r in records:
                    payload = r.payload or {}
                    key = (
                        int(payload.get("material_id", 0)),
                        int(payload.get("material_version", 0)),
                        str(payload.get("agent_id", "")),
                    )
                    groups[key] = groups.get(key, 0) + 1
                if offset is None:
                    break
        return [
            {
                "material_id": material_id,
                "agent_id": int(agent) if agent.isdigit() else None,
                "version": version,
                "chunks": chunks,
            }
            for (material_id, version, agent), chunks in sorted(groups.items())
        ]

    async def drop_collection(self) -> None:
        """Só para os testes (coleção própria de cada execução)."""
        async with self._guard("drop_collection"):
            await self._client.delete_collection(self.collection)
        self.ready = False
