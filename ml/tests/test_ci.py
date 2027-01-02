import json
import shutil

import pytest

from prizma_ml.ci import problems
from prizma_ml.paths import ROOT


@pytest.fixture
def copy(tmp_path):
    for name in (
        "dvc.lock",
        "params.yaml",
        "metrics.json",
        "metrics_kt.json",
        "metrics_grade.json",
    ):
        shutil.copy(ROOT / name, tmp_path)
    shutil.copytree(ROOT / "labels", tmp_path / "labels")
    return tmp_path


def test_committed_files_agree():
    assert problems() == []


def test_edited_metrics_are_noticed(copy):
    path = copy / "metrics.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"val_macro_f1": 0.1}))
    found = problems(copy)
    assert any("not the output" in p for p in found) and any("does not beat" in p for p in found)


def test_changed_parameters_and_bad_labels_are_noticed(copy):
    params = copy / "params.yaml"
    params.write_text(params.read_text(encoding="utf-8").replace("seed: ", "seed: 9"))
    labels = copy / "labels" / "dikw.csv"
    lines = labels.read_text().splitlines()
    labels.write_text("\n".join([*lines, lines[1]]))  # the same chunk twice
    found = problems(copy)
    assert any("seed changed" in p for p in found) and any("dikw.csv" in p for p in found)
