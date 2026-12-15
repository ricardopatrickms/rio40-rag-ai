# rag-ai

Microsserviço de IA/RAG do ecossistema Rio 40 Graus (baseado no wink-crm-ai / Kontaty).

## Papel

- Indexa materiais (`POST /v1/knowledge/materials`)
- Busca semântica no Qdrant (`POST /v1/knowledge/search`)
- Auth serviço↔serviço via HMAC (`X-Kontaty-*`), igual aos gateways Laravel

Os backends `rio40graus` e `promotor` são a fonte da verdade (MySQL). Este serviço
guarda só índice vetorial (Qdrant) + estado próprio (Postgres).

## Subir com o monorepo

```bash
# na raiz rio40graus/
docker compose up -d rag-ai rag-ai-postgres rag-ai-qdrant
```

API em `http://127.0.0.1:8095`. Health: `GET /health/live`.

## Configuração

1. Copie `.env.example` → `.env` e preencha `GEMINI_API_KEY` e os segredos HMAC.
2. Nos Laravel, use o **mesmo** `AI_SERVICE_KEY_ID` / `AI_SERVICE_SECRET` que em `AI_SERVICE_KEYS` (`id:secret`).
3. Isolamento no Qdrant: `workspace_id=1` (rio40graus) e `workspace_id=2` (promotor).

## Artisan útil (nos backends Laravel)

```bash
php artisan ai:ping
php artisan ai:reindex --sync
php artisan ai:reindex --status
```
