# Step 8: citation document names

Status: approved 2026-11-30. Done 2026-11-30: run `20261130T065604955892Z-generation`, every citation names a retrieved PDF. See the README section "Citation file names (step 8)".

## Goal

Make every citation name a real policy file, so the step 6 checks `right_policy`, `page_real` and `cites_answer` fail only when the answer cites the wrong place, not because of a formatting slip.

In the step 6 run, `q031` cited `doc_name = "fremtind_bil_ansvar.pdf | side 2"`. The generator copied the chunk header `[fremtind_bil_ansvar.pdf | side 2]` from the prompt. The answer was graded correct, but it failed 3 of 6 checks.

## Non-goals

- Changing search, the chunks, the generator model or the checks.
- Rewriting bad names after the call (for example, cutting at ` | `). That would hide the error instead of preventing it.

## Design

1. The prompt header gives the file name and the page as separate labeled fields:

   ```
   [Dokument: fremtind_bil_ansvar.pdf, side: 2]
   ```

1. The answer schema allows only the file names of the retrieved chunks. `build_answer_model(doc_names)` makes a `Citation` model whose `doc_name` is a `Literal` of those names, so the provider's structured output can't return anything else. `RagAnswer` stays the same type for callers and tests.
1. The `doc_name` field gets a description: "Filnavnet til dokumentet, for eksempel fremtind_bil_ansvar.pdf, uten sidetall."

## Evaluation

- One new step 6 run on the same 20 questions with `hybrid_bm25`, checks version 2, judge v2. Compare each check with run `20261129T124719788918Z-generation`.
- Expected: every `doc_name` is one of the 5 PDFs. The 3 checks that failed on `q031` pass, unless it cites another page.
- The generator isn't repeatable, so other answers can change too. I list every answer whose checks changed. No new human grades unless an answer's content changes.

## Known flaws

- The bug happened once in 20 answers. One run can't show that it is gone, only that it didn't happen again.
- A `Literal` in the schema adds an enum to the structured-output request. If the provider rejects it, I keep only items 1 and 3.

## Cost

- About $0.03 for 20 answers and $0.012 for judge v2. No embedding calls: queries use the saved embeddings.

## Acceptance criteria

1. Unit tests: the header format, and the schema rejects a `doc_name` that isn't a retrieved file. No API call.
1. The new run is logged with the comparison.
1. The README gets the result and the flaw.
