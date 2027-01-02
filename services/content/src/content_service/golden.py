"""Golden set (spec sections 8 and 9): score the lesson pipeline on 25 reference PDFs.

The PDFs are data, so they stay out of Git: ``golden/manifest.json`` lists each one (source,
licence, sha256) and ``fetch`` downloads them into ``data/golden/``. ``run`` processes the first
sections of every PDF (Data + Information, the default top-3 intelligences) and compares the scores
with the committed ``golden/baseline.json``; a drop fails the run. Results are cached in a JSON
file, so rerunning an unchanged prompt costs no tokens.

The score uses valid formats, grounding in the source and concept coverage. Where the NLI model is
on disk (``models/nli``), formats are also checked and rewritten as in production, and the share
that passes is reported against the 95% target. Usage (from the repo root):

    uv run python -m content_service.golden fetch
    uv run python -m content_service.golden run [--sections 1] [--only ID ...] [--update-baseline]
                                                      [--wait HOURS] [--local]
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from content_service.cache import MemoryCache
from content_service.config import ContentSettings
from content_service.pipeline import faithfulness
from content_service.pipeline.generate import (
    HOSTED,
    PROMPTS,
    FormatGenerator,
    build_generation_graph,
    build_sections,
    format_text,
    grounding,
    summarize,
)
from content_service.pipeline.graph import build_graph
from content_service.pipeline.language import language
from content_service.pipeline.routing import DEFAULT_PROFILE, top_intelligences
from content_service.worker import build_llm

ROOT = Path(__file__).resolve().parents[4]
GOLDEN_DIR = ROOT / "services" / "content" / "golden"
MANIFEST = GOLDEN_DIR / "manifest.json"
BASELINE = GOLDEN_DIR / "baseline.json"
PDF_DIR = ROOT / "data" / "golden"
CACHE_FILE = PDF_DIR / ".cache.json"
LOCAL_CACHE_FILE = PDF_DIR / ".cache-local.json"
LEVELS = ["data", "information"]
QUOTA_PAUSE = 900.0  # seconds
NLI_DIR = ROOT / "models" / "nli"
NLI_TARGET = 0.95
TOLERANCE = 2.0  # score points a PDF may lose against the baseline before the run fails


@dataclass(frozen=True, slots=True)
class GoldenPdf:
    id: str
    title: str
    source_url: str
    license: str
    sha256: str

    @property
    def path(self) -> Path:
        return PDF_DIR / f"{self.id}.pdf"


def load_manifest(path: Path = MANIFEST) -> list[GoldenPdf]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenPdf(**entry) for entry in data["pdfs"]]


class LocalNli:
    """inference-service's model in this process: no stack needs to run."""

    def __init__(self, model: Any) -> None:
        self.model = model

    async def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        found = await asyncio.to_thread(self.model.predict, pairs)
        return [float(p[1]) for p in found]


def load_nli() -> LocalNli | None:
    """None where the model or inference-service is not installed (the image, the nightly job)."""
    try:
        from inference_service.onnx_models import NLI_LABELS, NliModel
    except ImportError:
        return None
    if not (NLI_DIR / "tokenizer.json").exists() or NLI_LABELS[1] != "entailment":
        return None
    return LocalNli(NliModel(NLI_DIR))


def golden_score(valid: float, grounding: float, coverage: float) -> float:
    return round(100 * (0.3 * valid + 0.4 * grounding + 0.3 * coverage), 1)


def concept_coverage(names: list[str], texts: list[str]) -> float:
    if not names:
        return 1.0
    blob = " ".join(texts).lower()
    return round(sum(name.lower() in blob for name in names) / len(names), 3)


async def score_pdf(
    pdf: bytes, llm: Any, cache: MemoryCache, sections_limit: int, nli: LocalNli | None = None
) -> dict[str, Any]:
    start = time.perf_counter()
    state = await build_graph(llm, cache).ainvoke({"pdf": pdf, "max_pages": 600, "timings": {}})
    sections = build_sections(state["chunks"])[:sections_limit]
    covered = {o for s in sections for o in s.chunk_ords}
    # Concepts introduced in the scored sections should show up in their Information formats.
    expected = [c.name for c in state["concepts"] if c.first_ord in covered][:10]
    intelligences = top_intelligences(DEFAULT_PROFILE)
    generator = FormatGenerator(
        llm, cache, concurrency=1, max_wait=65, nli=nli, drafts=not llm.can_reach(HOSTED)
    )
    out = await build_generation_graph(generator).ainvoke(
        {
            "sections": sections,
            "intelligences": intelligences,
            "levels": LEVELS,
            "concepts": [c.name for c in state["concepts"]][:20],
            "results": [],
        }
    )
    summary = summarize(out["results"])
    requested = len(sections) * len(intelligences) * len(LEVELS)
    # What a learner would read is scored, written in this run or before a pause for the quota.
    texts, shares, checked, flagged = [], [], 0, 0
    for s in sections:
        keys = {generator.key(s, (i, lv)): lv for i in intelligences for lv in LEVELS}
        found = await cache.get_formats(list(keys))
        source = " ".join(text for _, text in s.chunks)
        names = [c.name for c in state["concepts"]][:20]
        texts += [format_text(c) for key, c in found.items() if keys[key] == "information"]
        shares += [grounding(c, source, names) for c in found.values()]
        if nli is not None and found and language(source) == "en":
            verdicts = await faithfulness.check(nli, list(found.values()), source)
            checked += len(verdicts)
            flagged += sum(not v.ok for v in verdicts)
    written = summary["generated"] + summary["cached"] + summary["drafted"]
    valid = written / requested if requested else 0.0
    grounded = round(sum(shares) / len(shares), 3) if shares else None
    coverage = concept_coverage(expected, texts)
    return {
        "pages": len(state["pages"]),
        "sections_scored": len(sections),
        "concept_source": state["concept_source"],
        "concepts": len(state["concepts"]),
        "valid_rate": round(valid, 3),
        "grounding": grounded,
        "concept_coverage": coverage,
        "score": golden_score(valid, grounded, coverage) if grounded is not None else None,
        "nli_checked": checked,
        "nli_flagged": flagged,
        "out_of_quota": any(r.missing and r.retry_after for r in out["results"]),
        "llm_calls": summary["calls"],
        "tokens": summary["prompt_tokens"] + summary["completion_tokens"],
        "cached_tokens": summary["cached_tokens"],
        "seconds": round(time.perf_counter() - start, 1),
    }


def compare(results: dict[str, dict], baseline: dict[str, dict]) -> list[str]:
    problems = []
    for pdf_id, base in baseline.items():
        got = results.get(pdf_id)
        if got is None:
            problems.append(f"{pdf_id}: not scored")
        elif got["score"] is not None and got["score"] < base["score"] - TOLERANCE:
            problems.append(f"{pdf_id}: score {got['score']} < baseline {base['score']}")
    return problems


def pass_rate(results: Iterable[dict[str, Any]]) -> float | None:
    """Share of formats the source supports after the rewrite, over the whole set."""
    counts = [(r.get("nli_checked", 0), r.get("nli_flagged", 0)) for r in results]
    checked = sum(c for c, _ in counts)
    return round(1 - sum(f for _, f in counts) / checked, 3) if checked else None


async def run(
    sections_limit: int,
    update_baseline: bool,
    only: Sequence[str] = (),
    wait_hours: float = 0,
    local: bool = False,
) -> int:
    """``wait_hours``: how long to wait for the free tier's daily quota, which comes back bit by
    bit. A whole set takes most of a day's tokens. ``local``: score the backup model instead, apart
    from the baseline, which is about the hosted ones."""
    no_hosted = {"llm_primary_key": ""} if local else {}
    settings = ContentSettings(_env_file=ROOT / ".env", **no_hosted)
    cache_file = LOCAL_CACHE_FILE if local else CACHE_FILE
    pdfs = [p for p in load_manifest() if not only or p.id in only]
    missing = [p.id for p in pdfs if not p.path.exists()]
    if not pdfs or missing:
        print(f"golden PDFs missing: {missing or 'manifest is empty'}; run `fetch` first")
        return 2
    cache = MemoryCache.load(cache_file)
    results: dict[str, dict] = {}
    nli = await asyncio.to_thread(load_nli)
    deadline = time.monotonic() + wait_hours * 3600
    async with httpx.AsyncClient() as client:
        llm = build_llm(settings, client)
        for pdf in pdfs:
            data = pdf.path.read_bytes()
            if hashlib.sha256(data).hexdigest() != pdf.sha256:
                print(f"{pdf.id}: sha256 mismatch, refusing to score a different file")
                return 2
            results[pdf.id] = await score_pdf(data, llm, cache, sections_limit, nli)
            while results[pdf.id]["out_of_quota"] and time.monotonic() < deadline:
                print(f"{pdf.id}: the models are out of quota, waiting", flush=True)
                await asyncio.sleep(QUOTA_PAUSE)
                results[pdf.id] = await score_pdf(data, llm, cache, sections_limit, nli)
            cache.save(cache_file)  # keep progress if a later PDF hits the quota
            print(pdf.id, json.dumps(results[pdf.id]), flush=True)
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    scored = {k: v for k, v in results.items() if v["score"] is not None}
    mean = round(sum(v["score"] for v in scored.values()) / len(scored), 1) if scored else None
    print(f"prompt {PROMPTS.version}  mean score {mean}")
    if (rate := pass_rate(results.values())) is not None:
        print(f"NLI pass rate {rate:.1%} (target {NLI_TARGET:.0%})")
    if local:
        return 0
    if update_baseline:
        same = baseline.get("prompt_version") == PROMPTS.version  # old scores are of old lessons
        merged = {**(baseline.get("pdfs", {}) if same else {}), **scored}
        BASELINE.write_text(
            json.dumps({"prompt_version": PROMPTS.version, "pdfs": merged}, indent=1) + "\n"
        )
        print(f"baseline updated: {BASELINE}")
        return 0
    expected = {k: v for k, v in baseline.get("pdfs", {}).items() if not only or k in only}
    problems = compare(results, expected)
    for problem in problems:
        print("REGRESSION", problem)
    return 1 if problems else 0


async def fetch() -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    status = 0
    async with httpx.AsyncClient(follow_redirects=True, timeout=60) as client:
        for pdf in load_manifest():
            if (
                pdf.path.exists()
                and hashlib.sha256(pdf.path.read_bytes()).hexdigest() == pdf.sha256
            ):
                print(f"{pdf.id}: present")
                continue
            resp = await client.get(pdf.source_url)
            resp.raise_for_status()
            if hashlib.sha256(resp.content).hexdigest() != pdf.sha256:
                print(f"{pdf.id}: sha256 mismatch, not saved")
                status = 1
                continue
            pdf.path.write_bytes(resp.content)
            print(f"{pdf.id}: saved ({len(resp.content) // 1024} KB)")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m content_service.golden")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the manifest's PDFs into data/golden/")
    run_p = sub.add_parser("run", help="score the golden PDFs and compare with the baseline")
    run_p.add_argument("--sections", type=int, default=1, help="sections scored per PDF")
    run_p.add_argument("--only", nargs="+", default=[], help="ids of the PDFs to score")
    run_p.add_argument("--update-baseline", action="store_true")
    run_p.add_argument("--wait", type=float, default=0, metavar="HOURS", help="wait for quota")
    run_p.add_argument("--local", action="store_true", help="score the local backup model")
    args = parser.parse_args()
    if args.command == "fetch":
        sys.exit(asyncio.run(fetch()))
    sys.exit(
        asyncio.run(run(args.sections, args.update_baseline, args.only, args.wait, args.local))
    )


if __name__ == "__main__":
    main()
