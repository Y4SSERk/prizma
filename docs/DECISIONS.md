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

## Open: week 3 targets need revisiting

- The Groq free tier is capped (about 100 requests and 200K tokens per day per model, 8K tokens
  per minute). At the spec's ≤ 35k tokens per lesson that is about 5 full lessons a day.
- The local fallback is slow on this laptop (i5-8365U, no GPU): about 3.5 minutes for the
  concept step alone with `llama3.2:3b`. Generating formats locally will not meet the < 20 s
  target; it works only as a slow backup.
- `prizma_llm_tokens_total{node}` (section 8) is not exported yet: the worker has no /metrics
  endpoint. Token counts are stored per job in `jobs.result` for now.
