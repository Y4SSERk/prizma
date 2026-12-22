"""chunk embeddings and DIKW tags, near-duplicate reuse, faithfulness of formats

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-22 10:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

LEVELS = "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')"


def upgrade() -> None:
    op.add_column("chunks", sa.Column("embedding", postgresql.ARRAY(sa.REAL())), schema="content")
    op.add_column("chunks", sa.Column("embedder", sa.String(64)), schema="content")
    op.add_column("chunks", sa.Column("dikw_level", sa.String(16)), schema="content")
    op.create_check_constraint(op.f("ck_chunks_dikw_level"), "chunks", LEVELS, schema="content")
    op.add_column("sections", sa.Column("reuse_hash", sa.String(64)), schema="content")
    op.add_column("adapted_outputs", sa.Column("faithfulness", sa.Float()), schema="content")
    op.add_column(
        "adapted_outputs",
        sa.Column("flagged", sa.Boolean(), server_default=sa.false(), nullable=False),
        schema="content",
    )


def downgrade() -> None:
    op.drop_column("adapted_outputs", "flagged", schema="content")
    op.drop_column("adapted_outputs", "faithfulness", schema="content")
    op.drop_column("sections", "reuse_hash", schema="content")
    op.drop_constraint(op.f("ck_chunks_dikw_level"), "chunks", schema="content")
    op.drop_column("chunks", "dikw_level", schema="content")
    op.drop_column("chunks", "embedder", schema="content")
    op.drop_column("chunks", "embedding", schema="content")
