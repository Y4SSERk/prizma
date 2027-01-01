"""quizzes, class courses, owner of cached LLM answers

Revision ID: 0004
Revises: 0003
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "content"
LEVELS = "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')"


def _cascade(table: str, column: str, target: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        [column], [f"{SCHEMA}.{target}.id"], name=f"fk_{table}_{column}_{target}", ondelete="CASCADE"
    )


def upgrade() -> None:
    op.add_column("courses", sa.Column("class_id", sa.Uuid()), schema=SCHEMA)
    op.create_index("ix_courses_class_id", "courses", ["class_id"], schema=SCHEMA)
    op.add_column("llm_cache", sa.Column("owner_id", sa.Uuid()), schema=SCHEMA)
    op.create_index("ix_llm_cache_owner_id", "llm_cache", ["owner_id"], schema=SCHEMA)
    op.create_table(
        "quizzes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("dikw_level", sa.String(16), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(LEVELS, name="ck_quizzes_dikw_level"),
        _cascade("quizzes", "course_id", "courses"),
        sa.PrimaryKeyConstraint("id", name="pk_quizzes"),
        sa.UniqueConstraint("course_id", "dikw_level", name="uq_quizzes_course_id_level"),
        schema=SCHEMA,
    )
    op.create_table(
        "quiz_questions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("quiz_id", sa.Uuid(), nullable=False),
        sa.Column("ord", sa.Integer(), nullable=False),
        sa.Column("concept_id", sa.Uuid(), nullable=False),
        sa.Column("stem", sa.Text(), nullable=False),
        sa.Column("options", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("correct", sa.Integer(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=False),
        sa.CheckConstraint("correct BETWEEN 0 AND 3", name="ck_quiz_questions_correct"),
        _cascade("quiz_questions", "quiz_id", "quizzes"),
        _cascade("quiz_questions", "concept_id", "concepts"),
        sa.PrimaryKeyConstraint("id", name="pk_quiz_questions"),
        sa.UniqueConstraint("quiz_id", "ord", name="uq_quiz_questions_quiz_id_ord"),
        schema=SCHEMA,
    )
    op.create_index(
        "ix_quiz_questions_concept_id", "quiz_questions", ["concept_id"], schema=SCHEMA
    )


def downgrade() -> None:
    op.drop_table("quiz_questions", schema=SCHEMA)
    op.drop_table("quizzes", schema=SCHEMA)
    op.drop_index("ix_llm_cache_owner_id", table_name="llm_cache", schema=SCHEMA)
    op.drop_column("llm_cache", "owner_id", schema=SCHEMA)
    op.drop_index("ix_courses_class_id", table_name="courses", schema=SCHEMA)
    op.drop_column("courses", "class_id", schema=SCHEMA)
