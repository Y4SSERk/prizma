"""exams and their submissions

Revision ID: 0003
Revises: 0002
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "core"


def _cascade(table: str, column: str, target: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        [column], [f"{SCHEMA}.{target}.id"], name=f"fk_{table}_{column}_{target}", ondelete="CASCADE"
    )


def upgrade() -> None:
    op.create_table(
        "exams",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("class_id", sa.Uuid(), nullable=False),
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("levels", postgresql.ARRAY(sa.String(16)), nullable=False),
        sa.Column("questions", postgresql.JSONB(), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        _cascade("exams", "class_id", "classes"),
        sa.PrimaryKeyConstraint("id", name="pk_exams"),
        schema=SCHEMA,
    )
    op.create_index("ix_exams_class_id", "exams", ["class_id"], schema=SCHEMA)
    op.create_table(
        "exam_submissions",
        sa.Column("exam_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=False),
        sa.Column("answers", postgresql.JSONB(), nullable=False),
        sa.Column(
            "submitted_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        _cascade("exam_submissions", "exam_id", "exams"),
        _cascade("exam_submissions", "user_id", "users"),
        sa.PrimaryKeyConstraint("exam_id", "user_id", name="pk_exam_submissions"),
        schema=SCHEMA,
    )
    op.create_index("ix_exam_submissions_user_id", "exam_submissions", ["user_id"], schema=SCHEMA)
    # The teacher's dashboard reads the mastery of one course for a whole class.
    op.create_index("ix_mastery_course_id", "mastery", ["course_id"], schema=SCHEMA)


def downgrade() -> None:
    op.drop_index("ix_mastery_course_id", table_name="mastery", schema=SCHEMA)
    op.drop_table("exam_submissions", schema=SCHEMA)
    op.drop_table("exams", schema=SCHEMA)
