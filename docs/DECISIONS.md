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

## D8 · Inference reads MLflow over plain HTTP and keeps a local champion (week 4)

- **Built:** no MLflow client in the inference image; four REST calls, then a checksum check. The
  last champion stays on the `inference_data` volume, so the `ml` profile can be off.
- **Why:** the MLflow client adds a large dependency tree to a 448 MB service.
- MLflow's job execution is switched off: it started nine extra processes and ran out of its 1 GB
  limit. Without it the server uses about 380 MB.
- DVC pulls in celery and kombu as its own dependencies. They exist only in the training
  environment, never in a service image, and nothing here uses them.

## D9 · Faithfulness: supported claims, one regeneration (week 4)

- **Spec:** NLI on factual sentences, a failed section is regenerated at most twice, then flagged.
- **Built:** a claim counts as supported when a short passage of the section entails it or holds at
  least 60% of its words. A format with two or more claims and under half supported is regenerated
  **once**, told what to leave out, then flagged (`flagged`, `faithfulness` in the lesson API).
- **Why:** every retry spends the free daily quota. Measured on 90 claims of the golden formats:
  about 60% supported, against 18% for the same claims compared with a different section, so the
  check is a useful signal but not proof. The NLI "contradiction" label was often wrong and is
  not used.
- **Open:** the spec's 95% pass rate is not measured yet on the golden set.

## D10 · Near-duplicates: same owner, same numbers and negations (week 4)

- **Spec:** chunks with cosine >= 0.97 reuse cached output.
- **Built:** a section is reused when all its chunks match pairwise at >= 0.97 **and** contain the
  same numbers and negations, within one owner's courses only. This completes D6.
- **Why:** embeddings hardly move when "40" becomes "70" or a "not" appears, and text from another
  user's private PDF must not leak through a near match.

## D11 · Embedding speed on the development laptop (week 4)

- **Target:** 32 chunks in 500 ms. **Measured:** about 3.6 s for 32 full-length chunks (i5-8365U).
- Long chunks are embedded in 256-token windows and averaged. Embeddings are computed once per chunk
  in the worker, so this adds a few seconds per lesson and no user request waits for it.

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
