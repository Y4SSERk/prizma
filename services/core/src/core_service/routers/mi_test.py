"""Multiple-intelligences test: 36 statements, one profile of 9 scores per learner (F04)."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, status

from core_service.db import SessionDep
from core_service.deps import CurrentUser
from core_service.learning import INTELLIGENCES, MI_TEST, mi_scores
from core_service.models import MIProfile
from core_service.schemas import MIAnswersIn, MIProfileOut, MITestOut

router = APIRouter(prefix="/mi-test", tags=["mi-test"])


def profile_out(profile: MIProfile) -> MIProfileOut:
    pairs = list(zip(INTELLIGENCES, profile.scores, strict=True))
    ranked = sorted(pairs, key=lambda p: -p[1])  # stable: ties keep the fixed order
    return MIProfileOut(
        scores=[{"intelligence": i, "score": s} for i, s in pairs],
        top=[i for i, _ in ranked[:3]],
        updated_at=profile.updated_at,
    )


@router.get("", response_model=MITestOut)
async def get_test(_: CurrentUser) -> dict:
    return MI_TEST


@router.post("", response_model=MIProfileOut)
async def submit_test(body: MIAnswersIn, user: CurrentUser, session: SessionDep) -> MIProfileOut:
    """Taking the test again replaces the profile."""
    try:
        scores = mi_scores(body.answers)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    profile = await session.merge(
        MIProfile(
            user_id=user.id, scores=scores, answers=body.answers, updated_at=datetime.now(UTC)
        )
    )
    await session.commit()
    return profile_out(profile)


@router.get("/profile", response_model=MIProfileOut)
async def my_profile(user: CurrentUser, session: SessionDep) -> MIProfileOut:
    profile = await session.get(MIProfile, user.id)
    if profile is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "MI test not taken yet")
    return profile_out(profile)
