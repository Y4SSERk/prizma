"""class groups of a course, exam questions

Revision ID: 0005
Revises: 0004
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "content"


def upgrade() -> None:
    op.add_column(
        "courses",
        sa.Column(
            "groups", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False
        ),
        schema=SCHEMA,
    )
    op.add_column("quizzes", sa.Column("exam_id", sa.Uuid()), schema=SCHEMA)
    op.drop_constraint("uq_quizzes_course_id_level", "quizzes", schema=SCHEMA)
    op.create_index(
        "uq_quizzes_practice",
        "quizzes",
        ["course_id", "dikw_level"],
        unique=True,
        schema=SCHEMA,
        postgresql_where=sa.text("exam_id IS NULL"),
    )
    op.create_index(
        "uq_quizzes_exam",
        "quizzes",
        ["exam_id", "dikw_level"],
        unique=True,
        schema=SCHEMA,
        postgresql_where=sa.text("exam_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.execute(f"DELETE FROM {SCHEMA}.quizzes WHERE exam_id IS NOT NULL")
    op.drop_index("uq_quizzes_exam", table_name="quizzes", schema=SCHEMA)
    op.drop_index("uq_quizzes_practice", table_name="quizzes", schema=SCHEMA)
    op.create_unique_constraint(
        "uq_quizzes_course_id_level", "quizzes", ["course_id", "dikw_level"], schema=SCHEMA
    )
    op.drop_column("quizzes", "exam_id", schema=SCHEMA)
    op.drop_column("courses", "groups", schema=SCHEMA)
