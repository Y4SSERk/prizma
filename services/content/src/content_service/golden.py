"""Golden set (spec sections 8 and 9): score the lesson pipeline on 10 reference PDFs.

The PDFs are data, so they stay out of Git: ``golden/manifest.json`` lists each one (source,
licence, sha256) and ``fetch`` downloads them into ``data/golden/``. ``run`` processes the first
sections of every PDF (Data + Information, the default top-3 intelligences) and compares the scores
with the committed ``golden/baseline.json``; a drop fails the run. Results are cached in a JSON
file, so rerunning an unchanged prompt costs no tokens.

Until NLI exists (week 4) the score uses: valid formats, grounding in the source, and concept
coverage. Usage (from the repo root):

    uv run python -m content_service.golden fetch
    uv run python -m content_service.golden run [--sections 2] [--update-baseline]
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from content_service.cache import MemoryCache
from content_service.config import ContentSettings
from content_service.pipeline.generate import (
    PROMPTS,
    FormatGenerator,
    build_generation_graph,
    build_sections,
    format_text,
    summarize,
)
from content_service.pipeline.graph import build_graph
from content_service.pipeline.routing import DEFAULT_PROFILE, top_intelligences
from content_service.worker import build_llm

ROOT = Path(__file__).resolve().parents[4]
GOLDEN_DIR = ROOT / "services" / "content" / "golden"
MANIFEST = GOLDEN_DIR / "manifest.json"
BASELINE = GOLDEN_DIR / "baseline.json"
PDF_DIR = ROOT / "data" / "golden"
CACHE_FILE = PDF_DIR / ".cache.json"
LEVELS = ["data", "information"]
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


def golden_score(valid: float, grounding: float, coverage: float) -> float:
    return round(100 * (0.3 * valid + 0.4 * grounding + 0.3 * coverage), 1)


def concept_coverage(names: list[str], texts: list[str]) -> float:
    if not names:
        return 1.0
    blob = " ".join(texts).lower()
    return round(sum(name.lower() in blob for name in names) / len(names), 3)


async def score_pdf(
    pdf: bytes, llm: Any, cache: MemoryCache, sections_limit: int
) -> dict[str, Any]:
    start = time.perf_counter()
    state = await build_graph(llm, cache).ainvoke({"pdf": pdf, "max_pages": 80, "timings": {}})
    sections = build_sections(state["chunks"])[:sections_limit]
    covered = {o for s in sections for o in s.chunk_ords}
    # Concepts introduced in the scored sections should show up in their Information formats.
    expected = [c.name for c in state["concepts"] if c.first_ord in covered][:10]
    intelligences = top_intelligences(DEFAULT_PROFILE)
    generator = FormatGenerator(llm, cache, concurrency=1, max_wait=65)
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
    keys = [generator.key(s, (i, "information")) for s in sections for i in intelligences]
    texts = [format_text(c) for c in (await cache.get_formats(keys)).values()]
    valid = (summary["generated"] + summary["cached"]) / requested if requested else 0.0
    grounding = summary["grounding_mean"]
    coverage = concept_coverage(expected, texts)
    return {
        "pages": len(state["pages"]),
        "sections_scored": len(sections),
        "concept_source": state["concept_source"],
        "concepts": len(state["concepts"]),
        "valid_rate": round(valid, 3),
        "grounding": grounding,
        "concept_coverage": coverage,
        # Grounding is only measured on newly generated formats; a fully cached rerun keeps the
        # baseline's value (the cached formats are the ones that were scored).
        "score": golden_score(valid, grounding, coverage) if grounding is not None else None,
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


async def run(sections_limit: int, update_baseline: bool) -> int:
    settings = ContentSettings(_env_file=ROOT / ".env")
    pdfs = load_manifest()
    missing = [p.id for p in pdfs if not p.path.exists()]
    if not pdfs or missing:
        print(f"golden PDFs missing: {missing or 'manifest is empty'}; run `fetch` first")
        return 2
    cache = MemoryCache.load(CACHE_FILE)
    results: dict[str, dict] = {}
    async with httpx.AsyncClient() as client:
        llm = build_llm(settings, client)
        for pdf in pdfs:
            data = pdf.path.read_bytes()
            if hashlib.sha256(data).hexdigest() != pdf.sha256:
                print(f"{pdf.id}: sha256 mismatch, refusing to score a different file")
                return 2
            results[pdf.id] = await score_pdf(data, llm, cache, sections_limit)
            cache.save(CACHE_FILE)  # keep progress if a later PDF hits the quota
            print(pdf.id, json.dumps(results[pdf.id]))
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    scored = {k: v for k, v in results.items() if v["score"] is not None}
    mean = round(sum(v["score"] for v in scored.values()) / len(scored), 1) if scored else None
    print(f"prompt {PROMPTS.version}  mean score {mean}")
    if update_baseline:
        merged = {**baseline.get("pdfs", {}), **scored}
        BASELINE.write_text(
            json.dumps({"prompt_version": PROMPTS.version, "pdfs": merged}, indent=1) + "\n"
        )
        print(f"baseline updated: {BASELINE}")
        return 0
    problems = compare(results, baseline.get("pdfs", {}))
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
    run_p.add_argument("--sections", type=int, default=2, help="sections scored per PDF")
    run_p.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    if args.command == "fetch":
        sys.exit(asyncio.run(fetch()))
    sys.exit(asyncio.run(run(args.sections, args.update_baseline)))


if __name__ == "__main__":
    main()
