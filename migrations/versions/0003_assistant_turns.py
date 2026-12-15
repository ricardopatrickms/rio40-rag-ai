"""Estado do assistente entre as rodadas de function calling (etapa 7).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-05
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # `state` é o JSON das contents cifrado (EncryptedSerializer, a chave do
    # checkpointer); `state_type` é o tipo que ele devolve junto. Vale 15
    # minutos desde a última gravação; cada gravação apaga as vencidas.
    op.execute(
        """
        CREATE TABLE ai_assistant_turns (
            turn_id       TEXT PRIMARY KEY,
            workspace_id  BIGINT NOT NULL,
            round         INTEGER NOT NULL,
            state_type    TEXT NOT NULL,
            state         BYTEA NOT NULL,
            expires_at    TIMESTAMPTZ NOT NULL,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX ai_assistant_turns_expires ON ai_assistant_turns (expires_at);
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ai_assistant_turns")
