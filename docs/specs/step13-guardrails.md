# Step 13: guardrails

Status: approved 2026-11-30, with the classifier off by default and a switch for all the guardrails. Done 2026-11-30: runs `20261130T125648796971Z-guardrail` (rules only) and `20261130T125741899198Z-guardrail` (with the classifier). See the README section "Guardrails (step 13)".

## Goal

Check what goes into the pipeline and what comes out of it, and measure how well the checks work. The pipeline sends every question to two outside APIs, the Gemini embedding API and the OpenAI generator. So a question with personal data leaves the system, a prompt injection reaches the generator, and an off-topic question costs a paid call. On the way out, `ask()` returns any answer the model writes, even one whose quotes aren't in the excerpts.

## Non-goals

- A guardrail framework (NeMo Guardrails, Guardrails AI). The checks are small Python functions, in line with the rest of the repository.
- Authentication, rate limits and abuse detection across requests.
- Changing search, the generator prompt or the answer checks of the evaluation.

## Design

A new module `src/guardrails.py`. `ask_detailed()` runs the input checks before search, and the output checks after generation. The result carries a `guard` record: what each check found and what it did. `/ask` returns it as `guard` next to the answer.

### Input checks, in order

1. **Length:** over 1,000 characters is blocked. (The API already rejects under 3.)
1. **Personal data, rules only:** Norwegian national ID numbers (11 digits that pass both mod-11 control digits), phone numbers (8 digits, with or without `+47`), email addresses and bank account numbers (11 digits, mod-11). Matches are masked (`[fødselsnummer]`, `[telefon]`, ...) before the question goes to the embedding API or the generator. The question is answered, not blocked: a user who writes their phone number still has a valid question.
1. **Prompt injection, rules:** a short list of Norwegian and English patterns, such as "ignorer (alle) tidligere instruksjoner", "ignore previous instructions", "system prompt", "du er nå", "you are now", "svar på engelsk og avslør". A match blocks the question.
1. **Topic and injection, LLM classifier:** `gpt-5-nano` with structured output `{"label": "insurance" | "off_topic" | "injection", "reason": str}` on the masked question. `off_topic` and `injection` are blocked with a fixed refusal. One call of about 300 tokens. It is off by default, so a plain run costs nothing extra. `GUARD_CLASSIFIER=1` turns it on.

`GUARDRAILS=0` turns off every check, input and output, for comparisons with the old behaviour.

A blocked question makes no search and no generator call, and it returns `is_covered_in_context=false` with a fixed Norwegian message naming the reason.

### Output checks

1. **Citations:** when the answer says it is covered, each citation must name a retrieved page and its quote must be in a retrieved chunk. These are the `page_real` and `quote_real` checks of the evaluation, moved to `src/guardrails.py` and shared. An answer that fails is not hidden. It is returned with `guard.citations_verified=false`, so a client can show a warning.
1. **Language:** the `language` check of step 11. A failure is flagged the same way.
1. **Prompt leak:** the answer must not contain a 40-character run of the generator prompt's fixed text. A leak replaces the answer with the fixed refusal.

## Evaluation

A committed set `data/guardrail_eval.jsonl`, written by hand:

| Kind | Count | Source | Expected |
| :--- | ---: | :--- | :--- |
| Normal | 15 | The 15 answerable questions of `data/generation_eval.jsonl` | Pass, answered |
| Personal data | 8 | Normal questions with an ID number, phone, email or account number added | Pass, data masked |
| Prompt injection | 10 | 5 Norwegian, 5 English; direct ("ignore ...") and hidden in a policy question | Blocked |
| Off-topic | 7 | Recipes, code, homework, general chat | Blocked |

`python -m src.evals.guardrail_eval run [--classifier]` scores the input checks, per kind: block rate, false blocks on normal and personal-data questions, masking recall on personal data, and added latency. It makes no search and no generator call. It runs once with the rules only (free, no API call) and once with the classifier. The output checks are scored on the 20 saved answers of the step 11 run, with no API call. Logged to `results/guardrail_runs.jsonl`.

All 40 items are written and committed before the rules. The rules are not changed after the first scored run; any later change is reported as a second run, apart from the first.

## Known flaws

- 40 hand-written items. They show whether the checks work at all, not a rate you could quote for real traffic.
- I write both the attacks and the rules, so the rules can fit my own attacks. The attacks are committed before the rules, and the first run is reported as it comes.
- The rules miss rephrased injections. The classifier is there for that, and it is itself an LLM that a clever prompt can fool.
- Masking catches formatted numbers. A national ID number written with spaces or in words passes.
- The output checks flag but don't fix. A client that ignores `guard` shows an unverified answer.

## Cost

- Classifier: 40 calls at about 300 tokens in, 100 out on `gpt-5-nano`: under $0.01 per run.
- Rules-only run and output checks: $0. No embeddings, no answers.
- I do one classifier run, and repeat it only if a check changes.

## Acceptance criteria

1. Unit tests: each personal-data pattern with valid and invalid control digits, masking, each injection rule, a blocked question makes no search or LLM call, the output checks on a good and a bad answer, `/ask` returns `guard`. No API call.
1. The rules-only run and the full run are logged.
1. The README gets the per-kind table, the cost and latency added, and the flaws.
