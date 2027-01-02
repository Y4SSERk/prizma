"""`make simulate-drift`: shifted traffic for both models, to show the alerts working.

python -m prizma_ml.simulate --scenario shifted   # default: drift alert + delayed metric drop
python -m prizma_ml.simulate --scenario normal    # control: the same traffic without the shift

- Knowledge tracing: synthetic students. Shifted ones know little and answer almost at random, so
  their history says less about their next answer than it did in training.
- DIKW: passages about a subject the tagger never saw (the Python language reference, which ships
  with Python, so nothing is downloaded). Normal: unseen passages of the training PDFs. The test
  PDFs would not do: they cover other subjects on purpose, which is drift.

Rows are marked ``simulated`` in the log: real monitoring never sees them. The drift check then runs
on this run's rows only; `make monitor` puts the real figures back.
"""

import argparse
import json
import re
import time
from pydoc_data.topics import topics

import numpy as np

from prizma_common.kt import FEATURES, Learner
from prizma_ml.corpus import passages, sample
from prizma_ml.kt import load_split
from prizma_ml.monitor import DAY, REPORT, Services, check, propose
from prizma_ml.paths import DATASET, params, read_rows
from prizma_ml.registry import make_client

STUDENTS, SKILLS, ROUNDS, PER_SKILL = 60, 8, 3, 4
KT_BATCH, DIKW_BATCH = 64, 16


def weak_students(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Features before each answer, and the answer: about 30% right whatever came before."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    for _ in range(STUDENTS):
        learner = Learner()
        for _ in range(ROUNDS):
            for skill in rng.permutation(SKILLS):
                for _ in range(PER_SKILL):
                    x.append(learner.features(int(skill), prior=0.65))
                    correct = bool(rng.random() < 0.3)
                    learner.observe(int(skill), correct)
                    y.append(int(correct))
    return np.array(x, dtype=np.float32), np.array(y)


def usual_students(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Real held-out answers."""
    x, y = load_split("test")
    rows = np.random.default_rng(seed).choice(len(x), STUDENTS * SKILLS * ROUNDS, replace=False)
    return x[rows], y[rows]


def new_subject(count: int = 120) -> list[str]:
    """Paragraphs long enough to tag, from the Python language reference."""
    found = []
    for name in sorted(topics):
        for paragraph in re.split(r"\n\s*\n", topics[name]):
            text = " ".join(paragraph.split())
            if 300 <= len(text) <= 1500:
                found.append(text)
    found = list(dict.fromkeys(found))  # some paragraphs are printed under two topics
    step = max(1, len(found) // count)
    return found[::step][:count]


def send_kt(services: Services, x: np.ndarray, y: np.ndarray) -> int:
    labels = []
    for start in range(0, len(x), KT_BATCH):
        items = [
            dict(zip(FEATURES, map(float, r), strict=True)) for r in x[start : start + KT_BATCH]
        ]
        body = {"items": [[item[f] for f in FEATURES] for item in items]}
        resp = services.inference.post(
            "/predict/mastery", json=body, headers={"X-Simulation": "true"}
        ).raise_for_status()
        ids = [p["id"] for p in resp.json()["predictions"]]
        answers = y[start : start + KT_BATCH]
        labels += [{"id": i, "label": str(int(a))} for i, a in zip(ids, answers, strict=True)]
    return services.put_labels(labels)


def send_dikw(services: Services, texts: list[str]) -> int:
    for start in range(0, len(texts), DIKW_BATCH):
        part = texts[start : start + DIKW_BATCH]
        made = services.inference.post("/embed", json={"texts": part}).raise_for_status().json()
        services.inference.post(
            "/predict/dikw",
            json={"embeddings": made["vectors"]},
            headers={"X-Simulation": "true"},
        ).raise_for_status()
    return len(texts)


def usual_passages(seed: int, count: int = 120) -> list[str]:
    """Passages nobody labelled, from the PDFs the tagger was trained on, in the same mix."""
    known = read_rows(DATASET)
    train = set(known.loc[known["split"] == "train", "pdf_id"])
    fresh = passages(train)
    fresh = fresh[~fresh["chunk_hash"].isin(known["chunk_hash"])]
    fresh = fresh[fresh["text"].str.len() <= 8000]  # as in the training set
    return sample(fresh, count, params()["sample"]["max_per_pdf"], seed)["text"].tolist()


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.simulate")
    parser.add_argument("--scenario", choices=["shifted", "normal"], default="shifted")
    scenario = parser.parse_args().scenario
    services, seed = Services.from_env(), params()["seed"]
    start = time.time()
    if scenario == "shifted":
        kt = send_kt(services, *weak_students(seed))
        dikw = send_dikw(services, new_subject())
    else:
        kt = send_kt(services, *usual_students(seed))
        dikw = send_dikw(services, usual_passages(seed))
    print(f"{scenario}: {kt} mastery and {dikw} DIKW predictions in {time.time() - start:.0f} s")
    client = make_client()
    check(client, services, simulated=True, days=(time.time() - start + 2) / DAY)
    if scenario == "shifted":  # the control must not touch a real proposal
        propose(client, json.loads(REPORT.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
