from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inference_service.onnx_models import EMBEDDING_DIM
from prizma_common.grading import MAX_REFERENCES
from prizma_common.kt import FEATURES

MAX_ITEMS = 64
Text = Annotated[str, Field(min_length=1, max_length=8000)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Vector = Annotated[list[Finite], Field(min_length=EMBEDDING_DIM, max_length=EMBEDDING_DIM)]
Level = Literal["data", "information", "knowledge", "wisdom"]
Grade = Literal["wrong", "partial", "right"]
ModelName = Literal["dikw", "kt", "grade", "review"]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmbedIn(_In):
    texts: list[Text] = Field(min_length=1, max_length=MAX_ITEMS)


class EmbedOut(BaseModel):
    model_version: str
    vectors: list[list[float]]


class DikwIn(_In):
    """Texts, or embeddings already computed by /embed (computed once, reused)."""

    texts: list[Text] | None = Field(default=None, min_length=1, max_length=MAX_ITEMS)
    embeddings: list[Vector] | None = Field(default=None, min_length=1, max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def exactly_one(self) -> "DikwIn":
        if (self.texts is None) == (self.embeddings is None):
            raise ValueError("send either texts or embeddings")
        return self


class DikwPrediction(BaseModel):
    id: str
    level: Level
    probabilities: dict[str, float]


class DikwOut(BaseModel):
    model_version: str
    predictions: list[DikwPrediction]


class NliPair(_In):
    premise: Text
    hypothesis: Annotated[str, Field(min_length=1, max_length=2000)]


class NliIn(_In):
    pairs: list[NliPair] = Field(min_length=1, max_length=MAX_ITEMS)


class NliPrediction(BaseModel):
    id: str
    label: Literal["contradiction", "entailment", "neutral"]
    probabilities: dict[str, float]


class NliOut(BaseModel):
    model_version: str
    predictions: list[NliPrediction]


class MasteryIn(_In):
    """One feature vector per concept, in the order of ``prizma_common.kt.FEATURES``."""

    items: list[
        Annotated[list[Finite], Field(min_length=len(FEATURES), max_length=len(FEATURES))]
    ] = Field(min_length=1, max_length=MAX_ITEMS)


class MasteryPrediction(BaseModel):
    id: str
    p: float


class MasteryOut(BaseModel):
    model_version: str
    predictions: list[MasteryPrediction]


Answer = Annotated[str, Field(min_length=1, max_length=2000)]


class OpenAnswer(_In):
    """An answer in the learner's own words, and what a right one says."""

    answer: Answer
    references: list[Answer] = Field(min_length=1, max_length=MAX_REFERENCES)


class GradeIn(_In):
    items: list[OpenAnswer] = Field(min_length=1, max_length=16)


class GradePrediction(BaseModel):
    id: str
    grade: Grade
    probabilities: dict[str, float]


class GradeOut(BaseModel):
    model_version: str
    predictions: list[GradePrediction]


class AnswerRecord(_In):
    """A learner's answers on one concept so far."""

    right: int = Field(ge=0, le=100_000)
    wrong: int = Field(ge=0, le=100_000)


class ReviewIn(_In):
    items: list[AnswerRecord] = Field(min_length=1, max_length=MAX_ITEMS)


class ReviewPrediction(BaseModel):
    id: str
    half_life_days: float


class ReviewTimesOut(BaseModel):
    model_version: str
    predictions: list[ReviewPrediction]


class LoggedPrediction(BaseModel):
    id: str
    ts: float
    model_version: str
    features: dict[str, Any]
    prediction: dict[str, Any]
    label: str | None


class PredictionLabel(_In):
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    label: str = Field(min_length=1, max_length=32)


class LabelsIn(_In):
    labels: list[PredictionLabel] = Field(min_length=1, max_length=5000)


class LabelsOut(BaseModel):
    updated: int


class DriftScore(_In):
    model: ModelName
    feature: str = Field(min_length=1, max_length=64)
    score: Finite


class DelayedMetric(_In):
    model: ModelName
    metric: str = Field(min_length=1, max_length=64)
    value: Finite


class MonitoringIn(_In):
    """The last monitoring run; it replaces the previous one."""

    drift: list[DriftScore] = Field(default=[], max_length=200)
    delayed: list[DelayedMetric] = Field(default=[], max_length=50)


class ReloadOut(BaseModel):
    reloaded: bool
    versions: dict[str, str]


Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class GroupsIn(_In):
    """One MI profile per student: 9 scores in [0, 1]. Who they are is not sent."""

    profiles: list[Annotated[list[Share], Field(min_length=9, max_length=9)]] = Field(
        min_length=1, max_length=500
    )


class ProfileGroup(BaseModel):
    members: list[int]  # positions in the request
    scores: list[float]  # mean profile


class GroupsOut(BaseModel):
    groups: list[ProfileGroup]  # the largest first
    bic: list[float]  # for 1, 2, 3 groups
    silhouette: float | None
