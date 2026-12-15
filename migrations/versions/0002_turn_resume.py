"""Resposta do /resume guardada para a idempotência (etapa 6).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # O mesmo /resume repetido devolve a resposta gravada; corpo diferente é
    # conflito. O aceite confere o checkpoint final (o do resume, se houver).
    op.execute(
        """
        ALTER TABLE ai_turn_requests
            ADD COLUMN resume_hash TEXT,
            ADD COLUMN resume_response JSONB,
            ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT now();
        """
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE ai_turn_requests DROP COLUMN IF EXISTS resume_hash, "
        "DROP COLUMN IF EXISTS resume_response, DROP COLUMN IF EXISTS updated_at"
    )
