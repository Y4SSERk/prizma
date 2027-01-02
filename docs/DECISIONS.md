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
  with bounded concurrency, and the section being read is generated first (D21).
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
  model). Local Ollama writes short drafts only (D27).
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
- **Open:** the spec's 95% pass rate is still not measured on the golden set.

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

## D12 · DIKW labels come from an LLM (week 4)

- **Spec:** 300 hand-made labels, 50 labelled twice, Cohen's kappa.
- **Built:** 300 labels suggested by an LLM and accepted unchecked. Each row says so
  (`source=llm`), and `make label` and `make kappa` are ready for a person to check them.
- **Impact:** the tagger's Macro-F1 (0.546 on 44 test passages, 95% CI 0.43–0.63) measures agreement
  with that LLM, not with a person. It beats its baselines (0.145 and 0.387) but is under the
  0.75 below which the spec asks for 300 more labels. Nothing in a lesson depends on the tag alone.

## D13 · Who opens a level, and when (week 5)

- **Changed on 2027-01-01, on request:** the spec closed Knowledge and Wisdom until the level before
  was mastered. They can now be read at any time, marked "not ready yet"; only their quizzes wait,
  for every level before them (Data as well as Information). Reading ahead spends LLM quota on
  levels a learner may not reach: the section opened and the two after it, cached afterwards.
- Mastery is the knowledge-tracing probability averaged over a level's concepts; 0.85 passes the
  level, under 0.6 says "read again". Two clean rounds of a quiz are usually needed: one could
  be luck.
- content-service asks core-service with the user's own JWT, so it never decides access alone.
- A wrong answer shows the page to read again, not the right option.
- The ASSISTments file has no timestamps: "time since the last attempt" is counted in answers, in
  training and in the service alike.

## D14 · The worker (weeks 5 and 9)

- Two jobs run at once, so a quiz does not wait behind a lesson. A lease renewed every 10 s replaces
  a long fixed one; a job whose course is erased ends quietly and removes what it wrote.
- Background calls leave 4,000 tokens of each minute's quota free, and let calls a learner is
  waiting for go first. A model whose daily quota is used up is left alone until it returns.
- A call goes to whichever hosted model has room now; the main one when both do. The local model is
  always last: it needs minutes.
- Groq refuses an answer that misses an empty field, and sends the answer with the error. We read
  it and apply our own check, instead of paying for a second call.
- If the concept list is cut off, the hosted model is asked for a shorter one before the local one.
- Long PDFs get longer sections (about 10 a lesson). Contents pages are not taught.

## D15 · Drift monitoring (week 7)

- inference-service holds the drift and delayed-quality gauges; the Airflow task posts them. One
  place to scrape, and no Pushgateway.
- The training snapshot monitoring compares with (`reference.npz`) is stored in MLflow with the
  model it belongs to.
- PSI uses wider bins on small samples: ten bins on about 100 rows cross 0.2 by chance.
- `make simulate-normal` uses unseen passages of the training PDFs. The test PDFs cover other
  subjects, and the check rightly reports them as drift.
- A proposal is a tag on the champion and a line in the log. It never promotes.

## D16 · Airflow (week 7)

- One container runs the API server, scheduler and DAG processor, with LocalExecutor. Airflow pins
  its own dependencies, so it lives outside the workspace lock; DAG tasks run in a second
  environment built from `uv.lock`.
- It has its own Postgres role and schema, and a new password at every start. It listens on this
  machine only, without a login.

## D17 · Kubernetes (week 8)

- The namespace enforces the "restricted" pod standard, and network policies list who may call whom.
- kind runs with a mock LLM: a smoke test must not depend on a free quota. Use `OVERLAY=base` for
  the real one.
- Generated secrets are in the Terraform state file: local and ignored by Git.

## D18 · Left out of the MVP

- **Feast:** first to go under the spec's buffer rule. Both sides import the same feature code from
  `prizma-common`, which is the main thing Feast would have guaranteed.

## D19 · `json` instead of `orjson` (week 9)

- **Spec:** `orjson`. **Built:** the standard library's `json`.
- **Why:** every `orjson` release so far (3.13.0 is the latest) has open advisories without a fix:
  PYSEC-2026-4403 to 4406, two heap overflows, a use-after-free and a key mix-up. We parse text an
  LLM wrote from a stranger's PDF. Speed does not matter here: an LLM call takes seconds.
- The parser still refuses `NaN` and broken Unicode, as `orjson` did. It is one commit: revert it
  once a fixed release exists.

## D20 · Scanned pages are read with Tesseract

- **Spec:** PDFs with a text layer. **Built:** a page without one is rendered and read by Tesseract
  in the worker, four pages at a time. The page count, size and time limits still apply.
- **New dependency, and why:** `tesseract-ocr` (Debian package, English) is free, runs offline on
  the CPU and needs no Python package: it is called as a program. The image grows from 405 to
  551 MB and the worker's memory limit is now 512 MB.
- Words read with little confidence are dropped, and a page that stays unreadable is left out.
- Footers and headers, which OCR reads a little differently on each page, are compared by their
  words. This also drops a few short lines of real text (about 8 in 34 pages).
- Text outside the visible page is ignored: one PDF had half a page of it.
- **Measured** on purpose-made bad scans (150 dpi, tilted, noisy, one page sideways): 99% of the
  words found; 11 pages in 10 s, 34 pages in 38 s.

## D21 · Lessons are written as they are read

- **Spec:** the whole lesson after upload. **Built:** the first three sections after upload, then
  the section being read and the two after it. An unread section costs nothing.
- A learner who jumps to an unwritten section waits for it; it goes ahead of the background work.
- The prompt asks for 3 to 5 blocks and 100 to 170 words. A format under 40 words, from a section
  that has more to say, is written once more and the better one is kept.

## D22 · Class groups (week 10)

- **Spec:** GMM, k from 1 to 3 by BIC. **Built:** the same, with spherical components, written on
  numpy in inference-service. scikit-learn and scipy would add far more to the image than these 100
  lines; a test compares the two.
- **Two more rules.** A group has at least 3 students, and the silhouette must reach 0.35. BIC alone
  split most simulated classes that had no groups, and a needless split costs up to three times the
  tokens. With the rule about one class of 30 in twelve is still split for nothing; groups 0.3 apart
  on the 0 to 1 scale are found.
- **Each profile is compared with its own mean taken out.** Lessons follow what someone prefers, so
  a student who rates everything high does not form a group with others who do.
- **The course keeps the groups of the day it was uploaded.** A student reads with the group nearest
  to their profile, found at each request. Someone who joins later or retakes the test needs nothing
  recomputed, and nobody's group is stored.
- A format two groups share is written once. At upload each group gets its first three sections; a
  deeper level is written only for the groups that open it.

## D23 · Exams (week 11)

- **New questions, not the practice quiz:** that quiz shows its answers. The exam prompt lists the
  questions already asked and a near copy is dropped. The practice quiz is always written first, so
  it can never repeat an exam.
- **The teacher reads the questions before publishing** and may leave some out: an LLM wrote them.
- Publishing copies the questions into core-service. A class sitting an exam then does not depend on
  content-service, and nothing can change under it.
- One attempt, questions in a different order for each student, scores and answers only after the
  deadline plus one minute for slow connections. A blank counts as wrong. The answers update mastery
  at once, so a student can see on the progress page which concepts moved before the deadline.
- **Measured** with a class of 30 handing in at the same second, 18 questions each, on the
  development laptop: 95% wait less than 1.6 to 2.3 s, depending on the run (3.5 s before the answers were saved in one
  statement). `make gate-classroom` checks it stays under 5 s.
- A class can start 5 exams a day: each costs up to 8 LLM calls.

## D24 · The teacher's dashboard (week 11)

- It covers the lessons shared with the class. What students do with their own PDFs stays theirs.
- "Needs help" is a mean mastery under 0.6, the same mark that sends a learner back to the lesson.

## D25 · Live progress (week 12)

- **Spec:** SSE job progress. **Built:** one stream per course. The worker announces what it stores
  with Postgres `NOTIFY`; the API has one listening connection for all pages and passes "look again"
  on. An event carries no data, so there is no second place where access has to be checked.
- The page reads the stream with `fetch`, because `EventSource` cannot send the token. Without a
  stream it polls every 2 s as before; with one, every 30 s in case an event is lost.
- A stream ends after 10 minutes and access is checked again. One user can hold 6.
- When the free LLM quota is used up, the page says when writing continues.

## D26 · A concept explained another way (week 12)

- For a concept that needs another read, the learner can ask for their 4th, 5th or 6th strongest
  format: the lesson already used the first three.
- The prompt holds at most 3 passages, those about the concept. The result goes through the same NLI
  check and cache as a lesson, so the same page is written once for everybody, and is erased with
  the lesson.
- Nothing is written before someone asks: most learners pass most concepts.

## D27 · A local backup when the hosted quota is used up

- **When.** Both hosted models are out for 90 s or more, or unreachable. A shorter wait is better
  than a draft. Without any hosted key, the local model writes the lessons for good.
- **Which model.** The two installed on the demo laptop were compared on the same sections.
  `llama3.2:3b` took 115 to 128 s with accurate facts. `qwen3.5:0.8b` took 72 s but stated false
  facts that the NLI check let through. The slower one stays.
- **What it writes.** One small study card per section: a few facts, terms and questions. Code lays
  the same card out in all nine formats, so a section costs one call, not three. Claims the NLI
  model rejects are dropped. Each page says it is a short version; the next time it is opened with
  quota left, the hosted model replaces it.
- **Quiz.** Data and Information only: name to meaning and back, with wrong options taken from the
  course's other concepts. A meaning must be supported by a passage that names the concept. Never
  for an exam, which has to be the same quality for everyone.
- **Order.** The model uses the whole CPU, so one call runs at a time: the page being read first,
  then the concepts and the quiz, then the other sections.
- **Measured** with every hosted call refused, 11-page PDF: first page after 58 to 138 s, quiz of 10
  questions after 158 s. Turn it off with `LOCAL_DRAFTS=false`.

## D28 · Any PDF

- **Limits** went from 20 MB and 80 pages to 50 MB and 600 pages (the specification is updated). A
  512-page book is ready in 4 to 6 s, a 31 MB one in 3 to 7 s. Peak memory: 219 MB for the API,
  304 MB for the worker.
- **Repaired while reading:** slides, columns, rotated pages, mixed typed and scanned pages, broken
  text layers (read by OCR instead), Arabic stored backwards, unusable characters, one bad page in a
  good file. 24 awkward files were made to check this.
- **Refused with a reason the learner can act on:** locked with a password, damaged, no readable
  text, too big, too many pages.
- **Languages.** Lessons and quizzes are written in the language of the PDF. The stop words and
  definition patterns cover eight languages; the NLI and DIKW models are English, so other languages
  skip the grounding check. Right-to-left text is laid out from the right.
- **Time, without the AI** (worker container, i5-8365U): 0.02 to 0.6 s for typed courses, 2 s for 512
  pages, 0.7 to 1 s per scanned page. Other Tesseract settings were no faster, and more pages at once
  do not fit in the worker's memory.
- **The course opens once its text is stored**, about a second after the upload. Choosing the concepts
  takes an LLM call of 3 to 8 s, or 20 to 60 s on the local model, and the first lesson does not need
  it: key phrases found in the text guide it, and both calls run side by side. A quiz asked for
  before the concepts are there waits for them.
- **The file is deleted once the concepts are chosen**: only its text is used afterwards.
- One worker slot is kept for reading new uploads, so a PDF never waits behind long lesson jobs, and
  erasing a course stops its running job instead of spending more tokens on it.

## D29 · Security review (week 14)

Every endpoint was read against the OWASP API Security Top 10 (2023), then attacked on the running
stack. Each fix has a test.

| Risk | Found | Now |
| --- | --- | --- |
| API1 Object access | Nothing: owner, class member and teacher are checked everywhere | - |
| API2 Authentication | An erased account could still upload for up to 15 minutes | Every upload asks core whether the account exists |
| API3 Object properties | 422 answers repeated the input, passwords included. Database errors in the log quoted their data | Neither does |
| API4 Resource use | **One 50 MB PDF took Postgres past its memory and stopped the whole site** | Files are stored in pieces of 1 MB |
| | 50 MB uploads were received before the caller was known | Token, role and size are checked first; 64 MB in flight, one upload per user |
| | Sign-ups without limit; hashing 200 passwords stopped every other request for 8 s | 60 per address in 10 minutes; hashing runs on two threads of its own |
| | Deleting a course gave the day's upload back, and deleting an exam the day's exam | Both are counted on rows that stay until the account is erased |
| API5 Functions | Admin rights were read from the token, so a former admin kept them for 15 minutes | Read from the account |
| API6 Business flows | Nothing new: see the accepted risks | - |
| API7 Server-side requests | None: no endpoint takes a URL | - |
| API8 Configuration | API descriptions were public; personal answers had no cache rule; slow connections stayed open | Hidden; `no-store`; timeouts |
| API9 Inventory | `/metrics`, `/internal` and their spellings are all refused | - |
| API10 Other APIs | Model output is checked before use (D5, D27) | - |
| Input | NaN, half characters, NUL and very deep JSON gave a 500 | 422 |

- **Also found:** Caddy counts an MB as a million bytes, so files of 48.6 to 50 MB were refused. That
  had hidden the Postgres failure above.
- **Accepted:** anyone can sign up as a teacher; signing up with a known address says so (409); many
  accounts together can use up the free AI quota, after which the local model writes (D27); an access
  token stays valid for up to 15 minutes for reading.
- **Login limit** (specification changed, owner's decision): it was 5 a minute per address, which
  kept out a class that signs in from one school network. Now each account allows 5 wrong passwords a
  minute, known or not, and an address 60 logins. The price: one address can try 60 accounts a
  minute instead of 5, and someone who knows an address can keep its owner from signing in while
  they go on guessing. People already signed in are not affected.

## D30 · Fifty learners at once (week 14)

`make load-test`: 50 learners read, take quizzes and review through Caddy, 10 of them upload a PDF
of their own in the first seconds, a click every 2.5 to 7.5 s. The mock LLM answers, so this is our
own code. The app, the database and the 50 learners share one 4-core laptop.

| Run | Requests | p95, all | p95 after the first 20 s | Failed |
| --- | --- | --- | --- | --- |
| A click every 0.5 to 2.5 s, before the changes | 2,054 | 2,310 ms | not recorded | 1 |
| The same, after the first changes | 2,790 | 930 ms | not recorded | 1 |
| A click every 2.5 to 7.5 s, final build | 1,379 | 788 ms | **101 ms** | 0 |
| The same, the laptop slowed by heat | - | 1,563 ms | 1,409 ms | 6 |
| A click every 0.5 to 2.5 s, final build, slowed by heat | 1,478 | 3,459 ms | 2,748 ms | 20 |

The speed of this laptop changes by a factor of two to four when it is hot: a plain counting loop
shows the same swing. Two runs compare only when that loop takes the same time in both. The old
build was not measured at the calmer pace.


- **What was slow:** the embedding and NLI models took every core while lessons were checked. They
  now run one at a time on two threads, which costs them nothing (32 chunks: 3.8 s with two threads
  or four), and the containers people wait for come first when the CPU is full.
- **Per request:** uvloop and httptools (new dependencies: less CPU for the same work), one query
  instead of four to check class access, an index for the jobs of a course.
- **Failures in the hot runs** are calls between core and content that pass the 2 s limit of the
  specification. `HTTP_TIMEOUT_SECONDS` raises it; the default is unchanged.
- **Steadier:** core ran out of its 160 MB and restarted under load, so it has 256 MB.
- **Left:** while everybody arrives and ten lessons are written, pages take longer than 200 ms. A
  stack sampler found no code that blocks: the CPU is full.

## D31 · Answers in the learner's own words (week 12)

Under a quiz question answered right, a learner can say it in their own words. inference-service
compares the text with the answer and returns wrong, partly right or right.

- **Model:** logistic regression on six measures of closeness to a reference answer: the embedding
  cosine, and the shares of words, word pairs and 4-letter pieces in common. Trained on 4,200
  answers to 7 school questions, each compared with one to three full-mark answers.
- **Result on 3 questions never seen** (1,800 answers, quadratic weighted kappa averaged over the
  questions): **0.428**, against 0.120 for the TF-IDF baseline. Two people agree at 0.841.
- **So it is practice only.** It is half as good as a second person. It changes neither mastery nor
  marks, the page calls it an estimate, and it stands next to the answer itself.
- **Length is left out.** With it, cross-validation gains 0.006 (0.365 against 0.359), and the model
  marks a short right answer wrong.
- **What it cannot see:** a denial. "Vapour cools into water" for a question on evaporation is
  partly right to it, because the words are the same. The NLI model was tried for this and added
  nothing reliable (0.248 against 0.221 on 555 answers, at 0.3 s each).
- **Privacy:** answers are not stored. The prediction log keeps the six measures.
- **The key does not leak:** the answer comes back only for a question already answered right.
- **Data:** the specification's ASAP-SAS set, from Zenodo (10.5281/zenodo.7641696, CC BY 4.0). It
  has no model answers, hence the full-mark answers as references.

## D32 · When to review (week 12)

The half-life model is built, and **not trained yet**: fixed Leitner intervals still run.

- **Model:** how long a memory lasts grows with right answers and shrinks with wrong ones (half-life
  regression). The next review comes when recall is expected to fall to 85%, after 1 to 60 days.
- **Missing:** the Duolingo log (361 MB). Its site asks for a browser, so a person downloads it, then
  `make review-data FILE=...` keeps a sample and trains. `make train` leaves this step out.
- **Gate:** promotion wants a lower recall error than Leitner on later days. Until a model passes,
  the service has none and core uses the fixed intervals, as it also does when inference is away.
- **Tested so far** on made-up histories only: it finds the weights they were made with.
- **Monitoring** covers the tagger and knowledge tracing only: nobody marks the practice answers, and
  this model has no traffic.

## D33 · Is the MI test sound? (week 14)

`make validate-mi` exports the anonymous answers and checks them: Cronbach's alpha per
intelligence, how many factors they hold (parallel analysis) and whether each statement belongs to
its own, then a confirmatory model of nine related intelligences (CFI, RMSEA, SRMR).

- **Not run on real people yet.** It needs 200 respondents and refuses fewer; with 400 it tests on
  one half what it found in the other. Until then the profile is a preference, not a measurement.
- **The tool itself is tested** on made-up answers whose structure is known: it recovers it, and it
  rejects statements filed under the wrong intelligence, weak ones and repeated ones.
- Maximum likelihood on numpy and scipy, both already here: no new dependency. Answers from 1 to 5
  are treated as numbers.

## D34 · The golden set, with both models (week 15)

Scoring 25 PDFs takes more than a day of the free hosted quota, so the whole set was scored with the
local backup (`golden run --local`, about 2.5 minutes a PDF) and the hosted model on the first three.
One section per PDF, Data and Information, three formats each.

| | Hosted, 3 PDFs | Local, the same 3 | Local, all 25 |
| --- | --- | --- | --- |
| Score (0 to 100) | 77.9 | 72.5 | 73.2 (57.4 to 87.1) |
| Formats that pass the fact check | 17 of 18 | 18 of 18 | 150 of 150 |

- Every PDF gave valid lessons in every format. None failed or had to be skipped.
- The local pass rate is partly by construction: claims the NLI model rejects are dropped before the
  lesson is laid out, so what is left passes. The price shows in the concepts: its lessons name fewer
  of the section's key ideas.
- The two models are never mixed: each has its own cache, and the baseline of the nightly test holds
  hosted scores of the current prompt only. PDFs without a baseline are scored, not compared.

## D35 · One hosted model each

The concepts and the first lesson are asked for at the same moment, and a free model allows 8K tokens
a minute: together they did not fit. The lesson went to the small model, which ran out of room, and
then waited. Now the small model chooses the concepts, which it does as well as the large one on the
golden PDFs, and the large one's minute is kept for the lesson. On the local model, one call runs at
a time and the lesson goes first. **Not timed yet with a full quota.**

## Measured against the acceptance targets

On the development laptop (i5-8365U, 8 GB for Docker), 2027-01-01 and 02. "Mock" is the kind cluster with
a mock LLM: it shows what our own code costs, not what a learner waits with a real model.

| Target | Result | Met |
| --- | --- | --- |
| First 3 formats of a 30-page PDF in < 60 s | 34 pages: 7.8 s with quota left. With no quota at all, the local model: 43 to 79 s on 10 to 19 pages; 93 s on 34 pages when the quota ran out halfway, before D35. The course opens in about 1 s. Mock: 2.5 s | Only with quota left |
| An opened level in < 20 s | 2.3 s for one section by the hosted model; 145 s by the local one. Mock: 0.5 s | Only with quota left |
| API p95 under 200 ms, 50 learners | 101 ms once everybody has arrived, 788 ms with the first 20 s. Missed when the laptop is hot (D30) | **Only once settled** |
| A re-upload costs 0 tokens | 0 calls, all formats from the cache | Yes |
| Teacher, class code, shared lesson | Smoke test, Compose and kind | Yes |
| Bad tokens, roles, owners and reused refresh tokens refused | Tests and smoke test | Yes |
| `/predict/*` needs a key, rows carry `model_version` | Tests and smoke test | Yes |
| Models beat their baselines | DIKW 0.546 against 0.387 (labels by an LLM, see D12), KT AUC 0.758 against 0.620 | Yes |
| Promote and rollback live within 60 s | 22 s and 19 s. The drill set the alias by hand to an identical copy, because the gate refuses a model that is not better | Yes |
| Drift simulation fires both alerts | Both fire in Prometheus and Grafana; usual traffic fires none | Yes |
| CI on every PR in < 5 min, CD to kind | CI takes 70 to 110 s on GitHub. CD builds and publishes the four images, then passes the smoke test on a new kind cluster in about 2 min. Its first run failed: content had asked core for the API keys before core was up, and refused calls until the next try. A call now loads them itself | Yes |
| `app` profile <= 1.5 GB RAM | About 0.75 GB; 1.1 GB right after a 31 MB and a 512-page upload | Yes |
| <= 35K tokens per 30-page lesson | 34 pages read to the end at two levels: about 50K, estimated from real calls (15K is the text itself). The quota never allowed a whole run. A learner who reads three sections spends about 18K | **No** |
| >= 95% NLI pass rate on the golden set | Hosted model: 17 of 18 formats (94%) on 3 PDFs, where the free quota ended. Local model: 150 of 150 on all 25 PDFs, but its rejected claims are removed first (D34) | **Local yes, hosted just under, on 3 PDFs** |

`scripts/smoke.py` compares the 35K target with the tokens the provider did not serve from its
cache, and prints both figures.

**Lesson quality, three versions of the prompt** on the same three sections (water cycle and
photosynthesis, 18 formats each, Data and Information):

| Prompt | Words per format | Claims the NLI model finds in the source | Formats flagged |
| --- | --- | --- | --- |
| First | 43 | 63% | 3 |
| Longer lessons | 75 | 53% | 2 |
| Longer, and each sentence checked against a passage (current) | 78 | 73% | 1 |

The prompt asks for 100 words or more, so lessons are still short: asking again costs a call per
section, and the free quota is better spent on the next section.

Test coverage of the services and the shared library: 88% (gate: 70%).

## Known limits

- **Groq free tier:** 200K tokens a day and 8K a minute per model. Whole lessons take minutes in the
  background, and a day's quota is one or two long PDFs read to the end at every level.
  `MAX_COURSES_PER_DAY` (default 5) limits uploads, not reading. The quota comes back over 24 h.
- `gpt-oss` models sometimes break the strict JSON schema beyond repair; the other model answers.
- A scan counts toward the 50 MB upload limit, and scans are heavy: about 75 pages.
- OCR reads printed English only; typed PDFs work in any language. Handwriting, formulas and the text inside figures are not reliable.
- The local backup is slow on this laptop (i5-8365U, no GPU): about two minutes a section, and it
  writes less than the hosted model. It covers a used-up quota; it does not replace the quota.
- Some PDFs store "fi" and "ff" as single glyphs without a text mapping; they read as "f"
  ("simplifed"). The information is not in the file.
