# Step 14: Ragas

Status: approved 2026-12-03, with 3 repeats. Done 2026-12-03: run `20261203T093451189572Z-ragas`. See the README section "Ragas (step 14)".

## Goal

Score the saved answers with Ragas, the standard tool for RAG evaluation, and check its scores against the measures this repository already has: the human grades, the citation checks in code and the answer-sentence check. Step 6 did the same for the LLM judge. The question is whether the standard tool tells us something the existing measures don't, and whether it can be trusted on Norwegian answers.

## Non-goals

- Replacing the existing checks or the human grades.
- Changing Ragas's prompts or translating them to Norwegian. The point is to test the tool as shipped.
- New answers. Ragas scores the 20 saved answers of the step 11 run (`20261130T091945686897Z-generation`), so no generator call is made.
- Running Ragas in CI.

## Before this spec

Ragas 0.4.4 was installed in a separate test environment with `requirements.txt`. It installs without conflicts. In the project environment `openai` stays at 3.59.0. `MarkupSafe` is pinned to 3.0.3, the version in `requirements-rerank.txt`, so both files install together. It maps the settings that `gpt-5` models reject (`max_tokens`, `temperature`). One answer (`q092`) was scored with `gpt-5-nano` at `reasoning_effort="minimal"`. Results:

- faithfulness 0.0, context_precision 0.68, context_recall 1.0, in 17 calls for $0.0011.
- Faithfulness on the same answer, a second time: 0.33. Ragas split the Norwegian answer into 3 English statements. One was "The answer begins with a negative statement", which no excerpt can support.

## Design

A new script `src/evals/ragas_eval.py`, with Ragas pinned in a new `requirements-ragas.txt`, like `requirements-rerank.txt`. The script imports Ragas only when it runs, so the tests and CI don't need it.

| Metric | Ragas inputs | Items | Compared with |
| :--- | :--- | ---: | :--- |
| `faithfulness`: share of the answer's statements that the retrieved chunks support | question, answer, the 5 chunks as the generator saw them (with their `[Dokument: ..., side: ...]` header) | 20 | Human grades; `quote_real` |
| `context_precision`: whether the useful chunks rank first | question, answer sentence (`answer` in `data/generation_eval.jsonl`), the 5 chunks | 15 | Rank of the first chunk that contains the answer sentence, from the saved chunks (free) |
| `context_recall`: share of the answer sentence the chunks cover | question, answer sentence, the 5 chunks | 15 | `context_recall` check (answer sentence in a chunk) |

The 5 trap questions have no answer sentence, so they get only `faithfulness`. Their scores are reported apart from the others.

- Grader: `gpt-5-nano`, `reasoning_effort="minimal"`, up to 8,192 output tokens.
- Repeats: 3. The probe shows that one score can change between runs, and the spread is part of the result.
- For `faithfulness`, the run also saves Ragas's statements and verdicts, so each disagreement can be read. This calls the metric's two internal steps, which is why Ragas is pinned.
- `python -m src.evals.ragas_eval run [--repeats 3]` logs to `results/ragas_runs.jsonl`, with one row per item and repeat in `results/ragas_runs/`. Each row holds the score, the tokens and the cost.

## Known flaws

- 20 answers, of which 17 were graded correct. A score that separates good from bad answers has only 3 that aren't correct to show it.
- Faithfulness and the human grades measure different things: support by the chunks against a right answer. A refusal can be faithful and wrong (`q046`).
- Ragas's prompts are English, and it rewrites Norwegian answers as English statements. Its errors can come from the translation, not the answer.
- `gpt-5-nano` grades with a fixed temperature of 1, so the scores vary. 3 repeats show how much, but don't remove it.

## Cost

About $0.02 per repeat: 15 answers at $0.0011 for all three metrics, 5 traps at about $0.0003 for faithfulness. 3 repeats: about $0.06.

## Acceptance criteria

1. Unit tests with a fake grader: the inputs per metric, traps skip the context metrics, the agreement tables, the cost. No API call, no Ragas import.
1. One logged run with 3 repeats.
1. A README section with the per-metric table against the existing measures, the spread across repeats, cost and latency, and a verdict: what Ragas adds, and where it is wrong.
