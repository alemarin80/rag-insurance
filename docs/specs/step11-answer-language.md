# Step 11: answer language

Status: approved 2026-11-30. Done 2026-11-30: run `20261130T091945686897Z-generation`, language 20 of 20. See the README section "Answer language (step 11)".

## Goal

Make the generator answer in the language of the question, and catch it in code when it doesn't. In the step 8 run, `q033` was asked in Norwegian and answered in English ("If you want an increased insurance sum for high-value items, ..."). Neither judge v2 nor v3 marked it down, because the judge prompt asks only about facts.

## Non-goals

- Changing search, the citations, the judge or the human grading rule.
- A language detection library. A word count is enough to tell Norwegian from English here.

## Design

1. The generator prompt gets one line before the excerpts: `Write the answer in the same language as the question.` The schema field already says so, and that wasn't enough once.
1. A new code check `language`: the answer isn't English when the question is Norwegian. `looks_english(text)` counts common English words (`the`, `and`, `is`, `you`, ...) and common Norwegian words (`og`, `er`, `ikke`, `som`, ...). The text is English if it has at least 3 English words and more English than Norwegian words. Short answers with neither pass.
1. Checks version 3, since a check is added. `recheck` gives the step 6 and step 8 runs the new check, with no API call. On those runs, only the step 8 `q033` fails it (tested by hand on all 40 answers).

## Evaluation

- `recheck` on the step 6 and step 8 runs: version 3 numbers, with no new calls.
- One new answer run on the same 20 questions. Every check, compared with the step 8 run. Answers whose facts change get a human grade, as in step 10. Answers with the same facts carry their step 8 grade.
- No judge run: the judge doesn't check the language.

## Known flaws

- The bug happened once in 40 answers. One run can't show that it's gone, only that the check would catch it.
- The word count only tells Norwegian from English. Another language or a mix of both in one answer can pass.
- The prompt change can change other answers. The comparison lists every answer whose checks or facts change.

## Cost

- About $0.03 for 20 answers. `recheck` is free.

## Acceptance criteria

1. Unit tests: `looks_english` on a Norwegian answer, an English answer and a short answer; the prompt has the language line; the `language` check in `run_checks`. No API call.
1. The rechecked and new runs are logged.
1. The README gets the result and the flaws.
