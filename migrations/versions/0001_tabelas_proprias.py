"""Tabelas próprias do serviço (seção 7.2 do planejamento).

Revision ID: 0001
Revises:
Create Date: 2026-12-05
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Thread de execução de uma conversa e o ponteiro aceito. O ponteiro só
    # avança no accept do Laravel (seção 9.2); a limpeza nunca apaga o
    # checkpoint apontado aqui (seção 9.5).
    op.execute(
        """
        CREATE TABLE ai_threads (
            thread_id               TEXT PRIMARY KEY,
            workspace_id            BIGINT NOT NULL,
            agent_id                BIGINT,
            contact_id              BIGINT,
            accepted_checkpoint_id  TEXT,
            accepted_turn_id        TEXT,
            pending_turn_id         TEXT,
            pending_since           TIMESTAMPTZ,
            status                  TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed')),
            has_sensitive           BOOLEAN NOT NULL DEFAULT FALSE,
            last_activity_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            closed_at               TIMESTAMPTZ,
            created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX ai_threads_workspace ON ai_threads (workspace_id, agent_id);
        CREATE INDEX ai_threads_retention ON ai_threads (status, last_activity_at);
        """
    )
    # Idempotência do turno: o mesmo turn_id devolve a resposta gravada sem
    # chamar o Gemini (seção 9.4).
    op.execute(
        """
        CREATE TABLE ai_turn_requests (
            turn_id       TEXT PRIMARY KEY,
            thread_id     TEXT,
            request_hash  TEXT NOT NULL,
            status        TEXT NOT NULL,
            response      JSONB,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX ai_turn_requests_created ON ai_turn_requests (created_at);
        """
    )
    op.execute(
        """
        CREATE TABLE index_operations (
            material_id   BIGINT PRIMARY KEY,
            workspace_id  BIGINT NOT NULL,
            version       INTEGER NOT NULL,
            content_hash  TEXT NOT NULL,
            status        TEXT NOT NULL,
            chunk_count   INTEGER,
            error         TEXT,
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE retention_runs (
            id             BIGSERIAL PRIMARY KEY,
            started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at    TIMESTAMPTZ,
            dry_run        BOOLEAN NOT NULL,
            counts         JSONB NOT NULL DEFAULT '{}'::jsonb,
            db_size_bytes  BIGINT,
            error          TEXT
        );
        CREATE INDEX retention_runs_started ON retention_runs (started_at);
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS retention_runs, index_operations, ai_turn_requests, ai_threads")
