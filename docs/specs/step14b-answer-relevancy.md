# Step 14b: Ragas answer relevancy

Status: approved 2026-12-07 (option C: Ragas `answer_relevancy`), cost approved the same day. Done 2026-12-08: run `20261208T101520350296Z-ragas`, $0.0104. A second run with Norwegian questions (`--norwegian`) was approved after the first showed a language effect: `20261209T093841307928Z-ragas`, $0.0109. See "Answer relevancy (step 14b)" in the answer evaluation report.

## Goal

The answer evaluation covers groundedness (citation checks in code), and correctness and completeness (one human grade per answer). Relevance, whether the answer addresses the question, isn't measured on its own. Score it with Ragas `answer_relevancy` on the same 20 saved answers as step 14, and compare the scores with the human grades.

## Non-goals

- New answers. The metric scores the 20 saved answers of the step 11 run (`20261130T091945686897Z-generation`), like step 14.
- Changing Ragas's prompts. The point is to test the metric as shipped. Exception, added after the first run: `--norwegian` appends "Write the question in Norwegian." for a second run.
- Rerunning the step 14 metrics. `--metrics` picks which metrics run; the default stays the three step 14 metrics.

## How the metric works

For each answer, the grader LLM writes a question that the answer would answer, 3 times (`strictness=3`), and flags whether the answer is noncommittal. The score is the mean cosine similarity between the embeddings of the 3 written questions and the real question. If all 3 are flagged noncommittal, the score is 0.

## Design

- `answer_relevancy` takes the question and the answer, so it runs on all 20 items. Traps are reported apart, as in step 14.
- Grader: `gpt-5-nano`, `reasoning_effort="minimal"`, as in step 14. Embeddings: OpenAI `text-embedding-3-small`, the Ragas default.
- The run saves the 3 written questions and the noncommittal flags for each answer, so a low score can be read. This calls the metric's steps directly, like faithfulness in step 14.
- Embedding tokens are counted and priced apart from the grader tokens.
- `python -m src.evals.ragas_eval run --metrics answer_relevancy --repeats 3`.

## Known flaws

- A refusal is noncommittal by design, so a correct refusal scores 0. On traps and on `q046` the score says nothing about quality.
- 17 of 20 answers are graded correct, so only 3 can show whether a low score marks a bad answer.
- Similarity between embeddings rewards wording close to the question, not a useful answer.
- Ragas's prompt is English and the answers are Norwegian.

## Cost

About $0.004 per repeat: 60 grader calls of about 450 tokens in (the Ragas prompt is 1,758 characters) and up to 100 out, plus about 2,000 embedding tokens. 3 repeats: about $0.01. Step 14 cost $0.062 for its 3 repeats, so this is well under that.

## Acceptance criteria

1. Unit tests with a fake grader and fake embeddings: inputs, the noncommittal rule, saved questions and flags, embedding cost, `--metrics` selection, summary by human grade. No API call, no Ragas import.
1. One logged run with 3 repeats.
1. A short section in the answer evaluation report: the scores against the human grades, the spread across repeats, cost, and a verdict.
