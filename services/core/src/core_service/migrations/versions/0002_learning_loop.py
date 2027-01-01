"""MI profiles, classes, attempts, mastery, prediction outcomes

Revision ID: 0002
Revises: 0001
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "core"
LEVELS = "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')"


def _now(name: str) -> sa.Column:
    return sa.Column(
        name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def _owner(table: str, column: str = "user_id") -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        [column], [f"{SCHEMA}.users.id"], name=f"fk_{table}_{column}_users", ondelete="CASCADE"
    )


def upgrade() -> None:
    op.create_table(
        "mi_profiles",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("scores", postgresql.ARRAY(sa.Float()), nullable=False),
        sa.Column("answers", postgresql.JSONB(), nullable=False),
        _now("updated_at"),
        _owner("mi_profiles"),
        sa.PrimaryKeyConstraint("user_id", name="pk_mi_profiles"),
        schema=SCHEMA,
    )
    op.create_table(
        "classes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("teacher_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("join_code", sa.String(8), nullable=False),
        _now("created_at"),
        _owner("classes", "teacher_id"),
        sa.PrimaryKeyConstraint("id", name="pk_classes"),
        sa.UniqueConstraint("join_code", name="uq_classes_join_code"),
        schema=SCHEMA,
    )
    op.create_index("ix_classes_teacher_id", "classes", ["teacher_id"], schema=SCHEMA)
    op.create_table(
        "memberships",
        sa.Column("class_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        _now("joined_at"),
        sa.ForeignKeyConstraint(
            ["class_id"],
            [f"{SCHEMA}.classes.id"],
            name="fk_memberships_class_id_classes",
            ondelete="CASCADE",
        ),
        _owner("memberships"),
        sa.PrimaryKeyConstraint("class_id", "user_id", name="pk_memberships"),
        schema=SCHEMA,
    )
    op.create_index("ix_memberships_user_id", "memberships", ["user_id"], schema=SCHEMA)
    op.create_table(
        "attempts",
        sa.Column("seq", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("submission_id", sa.Uuid(), nullable=False),
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("quiz_id", sa.Uuid(), nullable=False),
        sa.Column("question_id", sa.Uuid(), nullable=False),
        sa.Column("concept_id", sa.Uuid(), nullable=False),
        sa.Column("dikw_level", sa.String(16), nullable=False),
        sa.Column("choice", sa.Integer(), nullable=False),
        sa.Column("correct", sa.Boolean(), nullable=False),
        _now("created_at"),
        sa.CheckConstraint(LEVELS, name="ck_attempts_dikw_level"),
        _owner("attempts"),
        sa.PrimaryKeyConstraint("seq", name="pk_attempts"),
        schema=SCHEMA,
    )
    op.create_index("ix_attempts_user_id_seq", "attempts", ["user_id", "seq"], schema=SCHEMA)
    op.create_index("ix_attempts_concept_id", "attempts", ["concept_id"], schema=SCHEMA)
    op.create_table(
        "mastery",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("concept_id", sa.Uuid(), nullable=False),
        sa.Column("dikw_level", sa.String(16), nullable=False),
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("quiz_id", sa.Uuid(), nullable=False),
        sa.Column("concept", sa.String(200), nullable=False),
        sa.Column("p", sa.Float(), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("prediction_id", sa.String(32), nullable=True),
        sa.Column("box", sa.Integer(), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True), nullable=False),
        _now("updated_at"),
        sa.CheckConstraint(LEVELS, name="ck_mastery_dikw_level"),
        sa.CheckConstraint("p >= 0 AND p <= 1", name="ck_mastery_p"),
        sa.CheckConstraint("box BETWEEN 1 AND 4", name="ck_mastery_box"),
        _owner("mastery"),
        sa.PrimaryKeyConstraint("user_id", "concept_id", "dikw_level", name="pk_mastery"),
        schema=SCHEMA,
    )
    op.create_index("ix_mastery_user_id_due_at", "mastery", ["user_id", "due_at"], schema=SCHEMA)
    op.create_table(
        "levels_mastered",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("course_id", sa.Uuid(), nullable=False),
        sa.Column("dikw_level", sa.String(16), nullable=False),
        _now("mastered_at"),
        sa.CheckConstraint(LEVELS, name="ck_levels_mastered_dikw_level"),
        _owner("levels_mastered"),
        sa.PrimaryKeyConstraint("user_id", "course_id", "dikw_level", name="pk_levels_mastered"),
        schema=SCHEMA,
    )
    op.create_table(
        "prediction_outcomes",
        sa.Column("prediction_id", sa.String(32), nullable=False),
        sa.Column("label", sa.String(32), nullable=False),
        _now("created_at"),
        sa.PrimaryKeyConstraint("prediction_id", name="pk_prediction_outcomes"),
        schema=SCHEMA,
    )
    op.create_index(
        "ix_prediction_outcomes_created_at", "prediction_outcomes", ["created_at"], schema=SCHEMA
    )


def downgrade() -> None:
    for table in (
        "prediction_outcomes",
        "levels_mastered",
        "mastery",
        "attempts",
        "memberships",
        "classes",
        "mi_profiles",
    ):
        op.drop_table(table, schema=SCHEMA)
