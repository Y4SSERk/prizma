"""Uploaded files in pieces of 1 MB: one value of 50 MB took more memory than Postgres has."""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

SCHEMA = "content"
PART_BYTES = 1024 * 1024


def upgrade() -> None:
    op.create_table(
        "file_parts",
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(
            ["course_id"],
            [f"{SCHEMA}.course_files.course_id"],
            name="fk_file_parts_course_id_course_files",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("course_id", "n", name="pk_file_parts"),
        schema=SCHEMA,
    )
    # A PDF is compressed already: Postgres need not try again.
    op.execute(f"ALTER TABLE {SCHEMA}.file_parts ALTER COLUMN data SET STORAGE EXTERNAL")
    op.execute(
        f"""
        INSERT INTO {SCHEMA}.file_parts (course_id, n, data)
        SELECT f.course_id, p.n, substr(f.data, p.n * {PART_BYTES} + 1, {PART_BYTES})
        FROM {SCHEMA}.course_files f,
             generate_series(0, (length(f.data) - 1) / {PART_BYTES}) AS p(n)
        """
    )
    op.drop_column("course_files", "data", schema=SCHEMA)


def downgrade() -> None:
    op.add_column("course_files", sa.Column("data", sa.LargeBinary()), schema=SCHEMA)
    op.execute(
        f"""
        UPDATE {SCHEMA}.course_files f SET data = coalesce(
            (SELECT string_agg(p.data, ''::bytea ORDER BY p.n)
             FROM {SCHEMA}.file_parts p WHERE p.course_id = f.course_id), ''::bytea)
        """
    )
    op.alter_column("course_files", "data", nullable=False, schema=SCHEMA)
    op.drop_table("file_parts", schema=SCHEMA)
