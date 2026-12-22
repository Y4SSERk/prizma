# Labelling guide: DIKW level of a chunk

Pick the level of **what most of the text does**, not of its topic.

| Key | Level | The text mostly… | Typical signs |
| --- | --- | --- | --- |
| 1 | Data | states isolated facts | lists, names, dates, quantities, tables, one-line definitions |
| 2 | Information | connects and explains facts | causes, sequences, comparisons, how something works |
| 3 | Knowledge | shows how to use them | procedures, steps, worked examples, exercises, predictions |
| 4 | Wisdom | judges | trade-offs, limits, risks, ethics, when to choose or avoid something |

Rules for hard cases:

1. **Mixed text:** choose the level that covers more than half. If it is even, choose the higher one.
2. **"Why" is Information; "what should I do" is Knowledge; "is it worth it, and when" is Wisdom.**
3. A rule stated as a fact ("pilots must file a plan") is Data or Information. It is Wisdom only when
   the text weighs reasons.
4. Tables of contents, credits, reference lists: Data.
5. Unreadable or broken text: skip it (key 0). Skipped chunks are not used.

The first 50 are **blind**: you do not see the LLM's suggestion. Cohen's kappa on those 50 tells how
far the suggestions can be trusted, so please do not look at `build/suggestions.csv`.
