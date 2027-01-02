import httpx
import pytest

from inference_service.registry import BundleError, ModelRegistry, TabularModel


class FakeMlflow:
    """The three MLflow REST calls the registry makes."""

    def __init__(self, tmp_path, bundle) -> None:
        self.dirs = {
            "1": bundle(tmp_path / "remote" / "1"),
            "2": bundle(tmp_path / "remote" / "2", shift=1),
        }
        self.champion: str | None = None
        self.down = False
        self.downloads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("mlflow is off")
        path, params = request.url.path, request.url.params
        if path.endswith("/registered-models/alias"):
            if self.champion is None:
                return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
            v = self.champion
            return httpx.Response(200, json={"model_version": {"version": v, "run_id": f"run{v}"}})
        if path.endswith("/runs/get"):
            uri = f"mlflow-artifacts:/7/{params['run_id']}/artifacts"
            return httpx.Response(200, json={"run": {"info": {"artifact_uri": uri}}})
        self.downloads += 1
        run, _, _, name = path.rsplit("/", 3)[0].rsplit("/", 1)[-1], *path.rsplit("/", 3)[1:]
        return httpx.Response(200, content=(self.dirs[run[3:]] / name).read_bytes())


@pytest.fixture
def mlflow(tmp_path, bundle):
    return FakeMlflow(tmp_path, bundle)


@pytest.fixture
def registry(mlflow, tmp_path):
    client = httpx.AsyncClient(transport=httpx.MockTransport(mlflow.handler))
    return ModelRegistry(client, "http://mlflow", tmp_path / "cache")


def level(registry, axis) -> str:
    model = registry.models["dikw"]
    import numpy as np

    return model.classes[int(model.predict(np.array([axis(0)]))[0].argmax())]


async def test_promotion_and_rollback_switch_the_served_model(registry, mlflow, axis):
    assert not await registry.refresh("dikw")  # nothing promoted yet
    mlflow.champion = "1"
    assert await registry.refresh("dikw")
    assert level(registry, axis) == "data"
    assert not await registry.refresh("dikw")  # unchanged: no reload
    mlflow.champion = "2"
    assert await registry.refresh("dikw")
    assert level(registry, axis) == "information"
    mlflow.champion = "1"
    assert await registry.refresh("dikw")
    assert registry.models["dikw"].version == "1"
    assert mlflow.downloads == 4  # rollback reuses the local copy


async def test_champion_survives_restart_with_mlflow_off(registry, mlflow, tmp_path):
    mlflow.champion = "2"
    await registry.refresh("dikw")
    mlflow.down = True
    restarted = ModelRegistry(registry.client, "http://mlflow", tmp_path / "cache")
    assert restarted.load_cached("dikw")
    assert not await restarted.refresh("dikw")
    assert restarted.models["dikw"].version == "2"


async def test_corrupt_download_keeps_the_current_model(registry, mlflow):
    mlflow.champion = "1"
    await registry.refresh("dikw")
    (mlflow.dirs["2"] / "model.onnx").write_bytes(b"not onnx")
    mlflow.champion = "2"
    assert not await registry.refresh("dikw")
    assert registry.models["dikw"].version == "1"


def test_bundle_for_another_embedder_is_refused(tmp_path, bundle):
    with pytest.raises(BundleError, match="embedder"):
        TabularModel.load("dikw", "1", bundle(tmp_path / "b", embedder="other"))


def test_bundle_with_other_features_is_refused(tmp_path, kt_bundle):
    TabularModel.load("kt", "1", kt_bundle(tmp_path / "ok"))
    with pytest.raises(BundleError, match="feature list"):
        TabularModel.load("kt", "1", kt_bundle(tmp_path / "b", features=["age"]))


def test_no_local_copy(registry):
    assert not registry.load_cached("dikw")
