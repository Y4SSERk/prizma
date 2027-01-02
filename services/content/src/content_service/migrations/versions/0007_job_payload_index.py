"""Jobs are looked up by what they write, at every page read: index the payload."""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

SCHEMA = "content"


def upgrade() -> None:
    op.create_index(
        "ix_jobs_payload",
        "jobs",
        ["payload"],
        schema=SCHEMA,
        postgresql_using="gin",
        postgresql_ops={"payload": "jsonb_path_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_payload", "jobs", schema=SCHEMA)
