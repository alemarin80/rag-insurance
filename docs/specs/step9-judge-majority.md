# Step 9: judge majority of 3

Status: approved 2026-11-30. Done 2026-11-30: more repeatable (18 of 20 against about 16), no closer to the human grades. See the README section "Judge majority of 3 (step 9)".

## Goal

Make the judge's grades repeatable enough to compare runs. In step 6 and step 8, `t01` got a different grade from the same judge prompt (judge v1 `correct`, v2 `wrong`, v2 on the step 8 run `correct`). `gpt-5-nano` is a reasoning model and takes no temperature, so a single call can't be made repeatable. Three calls and a majority vote should flip less often.

## Non-goals

- Changing the judge prompt (v2), the judge model or the grades.
- Changing the generator or the checks.

## Design

- `judge --votes N` (default 1, as now). With N > 1, the judge is called N times per answer with the same prompt.
- The grade is the majority of the N votes. With 3 votes that are all different, the grade is `partly`.
- Results go to a separate file, `<run>.judge-v2-x3.jsonl`, one line per answer with the votes, their reasons, the majority and the tokens. The single-vote files stay as they are.
- `report` shows the majority grades and their agreement with the human grades, next to the single-vote ones.
- Resumable as now: an answer that already has all N votes is skipped.

## Evaluation

On the step 6 run `20261129T124719788918Z-generation`, which has human grades:

1. Two independent majority-of-3 passes, 6 calls per answer, 120 calls in total.
1. Repeatability: on how many of 20 answers do the two majorities agree? Compared with single votes: on how many answers do two single votes agree, averaged over the pairs among the 6 votes.
1. Agreement with the human grades for each majority pass, against 17 of 20 for the single v2 pass.

## Known flaws

- 20 answers are few. A drop from, say, 3 flips to 1 isn't measurable.
- A majority hides real doubt. The report keeps the votes, so a 2-to-1 split stays visible.
- The votes are calls to the same model with the same prompt. They aren't independent judges, so a systematic error (such as `q092`, the legal-aid exclusion) stays.

## Cost

- One v2 call costs about $0.00055 (step 8: $0.011 for 20). 120 calls: about $0.07.
- Later runs with `--votes 3`: about $0.035 per run instead of $0.011.

## Acceptance criteria

1. Unit tests: majority with 3, 2-to-1 and all-different votes; resume skips finished answers; `--votes 1` writes the same file and lines as now. No API call.
1. Both passes are logged, with the repeatability and agreement numbers.
1. The README gets the result, the cost and the flaws.
