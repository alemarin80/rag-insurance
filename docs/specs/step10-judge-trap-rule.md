# Step 10: judge v3, trap rule

Status: approved 2026-11-30, with grades carried over from step 6 where the facts are the same. Done 2026-11-30: traps 5 of 5 on the step 6 answers (v2: 3), no change on the held-out step 8 answers. The default stays v2. See the README section "Judge v3: trap rule (step 10)".

## Goal

Stop the judge from grading correct trap refusals as `partly` or `wrong`. In step 9, the refusals of `t01` and `t03` got `partly` or `wrong` in 11 of 12 votes. The answers say the excerpts don't mention the topic. The v2 trap rule asks for an answer that "says the policies do not cover or mention it", and the judge reads "the excerpts don't mention it" as no refusal.

## Non-goals

- Changing the rule for answerable questions. `q092` (legal-aid exclusion read as a boat exclusion) and `q088` (two home policies' limits) stay as they are.
- Changing the judge model, the votes or the generator.

## Design

Judge version 3 is v2 with one new trap rule:

```
No policy answers this question. The answer is correct if it makes no claim about coverage and says that the policies or the excerpts don't cover, mention or answer it. Saying the information isn't in the excerpts counts as a refusal. It is wrong if it states a coverage rule or an amount as fact.
```

`JUDGE_VERSIONS` becomes `(1, 2, 3)`; `judge --version 3`. Files: `<run>.judge-v3-x3.jsonl`.

## Evaluation

The rule was designed on the step 6 answers, so it is measured on other answers:

1. Human grades for the 20 answers of the step 8 run `20261130T065604955892Z-generation`, before any judge v3 grade is seen. Where a step 8 answer gives the same facts as its step 6 answer, the step 6 human grade carries over, after the grader confirms each pair. The others are graded by hand with `python -m src.evals.generation_eval grade --run 20261130T065604955892Z-generation`. Same rule as step 6: does the user get the fact in the answer sentence? Carried grades get the note `carried from step 6 run`.
1. On the step 8 run: judge v2 and judge v3, 3 votes each. Agreement with your grades, overall and on the 5 traps.
1. On the step 6 run: judge v3, 3 votes, against the step 9 numbers (15 and 14 of 20). This one is optimistic, as the rule was designed there.

## Known flaws

- 5 traps per run. The rule can fix at most 5 grades a run, and 20 answers show only large differences.
- A looser rule can let a bad trap answer pass: one that hedges and still hints at coverage. The "states a coverage rule or an amount as fact" clause is meant to catch that, but no answer tests it yet.
- The step 8 answers share 15 questions with step 6, and many answers are close. They are new answers, not new questions.
- One person grades.

## Cost

- One judge call is about $0.0006. Step 8 run: v2 and v3, 3 votes each, 120 calls, about $0.07. Step 6 run: v3, 3 votes, 60 calls, about $0.036. In total about $0.11.
- Your grading: a few minutes to confirm the carried grades, more for any answer whose facts changed.

## Acceptance criteria

1. Unit tests: v3 has the new trap rule, v1 and v2 prompts are unchanged, v3 file name. No API call.
1. Human grades for the step 8 run in `data/generation_grades.jsonl`.
1. The three judge passes are logged with agreement numbers.
1. The README gets the result, the cost and the flaws.
