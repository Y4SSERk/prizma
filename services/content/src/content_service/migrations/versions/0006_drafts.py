"""Drafts: formats a local model wrote while the hosted ones had no quota left."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

SCHEMA = "content"


def upgrade() -> None:
    op.add_column(
        "adapted_outputs",
        sa.Column("draft", sa.Boolean(), nullable=False, server_default=sa.false()),
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.execute(f"DELETE FROM {SCHEMA}.adapted_outputs WHERE draft")
    op.drop_column("adapted_outputs", "draft", schema=SCHEMA)
