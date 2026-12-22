# Decisions and spec deviations

`docs/CAHIER_DES_CHARGES.md` stays the source of truth. This file records where the build
deliberately differs from it, why, and what it affects. Each entry was approved before coding.

## D1 · pypdfium2 instead of PyMuPDF (week 2)

- **Spec:** section 4 lists PyMuPDF in content-worker.
- **Built:** `pypdfium2` (Apache-2.0 / BSD-3, PDFium bindings).
- **Why:** PyMuPDF is AGPL-3.0, which conflicts with this repository's MIT licence. pypdfium2
  extracts text as fast on CPU and ships wheels for Windows and Linux.
- **Impact:** none on features. pdfium marks words split across lines with U+FFFE, which
  `pipeline/pdf.py` removes.

## D2 · Free LLM tiers: hosted primary, local fallback (week 2)

- **Spec:** an external LLM API through its SDK; strong model for formats, cheap model for
  extraction (section 9).
- **Built:** one small OpenAI-compatible client on the shared httpx stack, no vendor SDK.
  Primary: Groq free tier (`openai/gpt-oss-120b`, JSON-schema output). Fallback: local Ollama
  (`llama3.2:3b`) with a compact schema. If both fail, a CPU-only "degraded" result from text
  analysis. All three are configurable through `LLM_*` environment variables.
- **Why:** the project must run on free options only, on a CPU-only laptop.
- **Impact:** `courses.concept_source` and `jobs.result.llm` record which path produced each
  result (endpoint, model, tokens, seconds).

## D3 · One concept call per PDF on a digest (week 2)

- **Spec:** F06, one batched LLM call per group of chunks.
- **Built:** CPU analysis first (RAKE-style candidates, definition sentences, first mentions),
  then a single call on a compact digest (headings + top 60 candidates with their source
  sentences, about 1.2k prompt tokens). The LLM may only select candidate ids; its names and
  definitions are kept only when grounded in the PDF's sentences, and prerequisite cycles are
  removed.
- **Why:** an order of magnitude fewer tokens than sending every chunk, which matters on free
  quotas, and the model cannot invent concepts.
- **Measured:** 30-page PDF → chunks + concepts in 5.3 s with the primary (exit gate: < 20 s).

## D4 · Sections are the unit of generation and caching (week 3)

- **Spec:** the format cache key is hash(chunk, intelligence, level, prompt version).
- **Built:** the same key over a *section* (consecutive chunks under one heading, at most about
  1.6k tokens): hash(section text, intelligence, level, prompt version). The prompt version is a
  hash of the prompt files, so editing a prompt never serves stale formats.
- **Why:** per-chunk generation needs about 180 calls for a 30-page lesson, against a free quota
  of 100 requests a day per model.

## D5 · One call per section for all requested formats (week 3)

- **Spec:** 3 formats generated concurrently with LangGraph `Send`.
- **Built:** one call per section returns every missing (intelligence, level) pair (6 for
  Data + Information), so the source text is sent once. `Send` fans out over *sections* instead,
  with bounded concurrency, and the first section is generated first.
- **Why:** a third of the requests and tokens. Measured: first 6 formats of a 30-page PDF in
  10–12 s including analysis (gate: < 60 s), about 3.1k prompt + 0.7–1.4k completion tokens per
  section. Provider prompt caching works: the stable prefix (rules, levels, the lesson's 3
  intelligence configs and examples) came back as 1,792 cached tokens.

## D6 · Exact duplicates only, until embeddings exist (week 3)

- **Spec:** near-duplicate chunks (cosine ≥ 0.97) reuse cached output.
- **Built:** identical text (same section hash) reuses cached formats and the cached concept call,
  so a re-upload costs 0 tokens. Cosine matching needs the embedding model from week 4.

## D7 · Formats: hosted models only, then wait (week 3)

- Format generation uses `openai/gpt-oss-120b`, then `openai/gpt-oss-20b` (Groq counts quota per
  model). Local Ollama is not used for formats: at about 5 tokens/s a section would take minutes.
- When both hosted models are out of quota, the job is deferred to the provider's reset time
  without spending an attempt; formats already made stay cached, so the retry resumes.
- `gpt-oss-120b` intermittently fails Groq's strict JSON-schema validation on the format schema
  (`json_validate_failed`); the 20b model then answers. Worth watching on the golden set.
- `reasoning_effort: low` on gpt-oss cuts hidden reasoning tokens.

## Open: week 3 targets need revisiting

- The Groq free tier is capped (100 requests and about 200K tokens per day per model, 8K tokens
  per minute; the request cap is confirmed by the response headers). A 30-page lesson needs about
  10 section calls for Data + Information, so the two models together allow roughly 15–20 full
  lessons a day, and 8K tokens per minute makes the whole lesson take several minutes in the
  background even though the first formats arrive in seconds. `MAX_COURSES_PER_DAY` (default 5)
  protects the budget.
- Golden set: 9 openly licensed PDFs (NASA guides, MIT OpenCourseWare notes); a 10th, the CDC
  epidemiology text, was dropped at 152 pages. The first baseline (prompt `e10d3aa6a443`) holds
  6 PDFs, mean score 77.9; `mit-algorithms-lec1`, `mit-probability-1a` and
  `mit-western-philosophy-ses1` are still unscored because gpt-oss-120b hit its 200K tokens/day
  cap. Rerun `golden run --update-baseline` after the reset (it merges). The first run exposed
  that Groq reports strict-JSON truncation as an HTTP 400, now mapped to truncation so the batch
  is split.
- On some sections gpt-oss-20b returns JSON that breaks the format schema (HTTP 400); with the
  primary out of quota, the section waits for the next window. Four golden PDFs used the
  degraded concept step because the hosted calls failed and the local fallback is too slow.
- The local fallback is slow on this laptop (i5-8365U, no GPU): about 3.5 minutes for the
  concept step alone with `llama3.2:3b`. Generating formats locally will not meet the < 20 s
  target; it works only as a slow backup.
- `prizma_llm_tokens_total{node}` (section 8) is not exported yet: the worker has no /metrics
  endpoint. Token counts are stored per job in `jobs.result` for now.
