# Docent Ingestion Plan

## Configuration
- Data path: HF dataset pndhpndh/opse-v2, runs/{full,v3,v4}/evals/*_quick/math_dump.jsonl (pulled locally)
- API key source: ~/.docent/docent.env

## Source Analysis
- 4 dumps (base, v2 r2, v3 r2, v4 r2), each 163 problem rows x 4 sampled completions (seed 17, 16k-token budget)
- Problem text from ../data/math_all.jsonl (same order as idx); prompt = problem + eval_math.py STUDENT_SUFFIX

## Proposed Docent Structure
- Collection: "OPSE math evals (avg@4)"
- AgentRun: one sampled answer (2608 total); one Transcript [user prompt, assistant answer]
- Metadata: model, model_description, bench, problem_idx, sample, seed, correct (math-verify, as score_math.py),
  truncated, finish_reason, answer_chars, gold_answer, predicted_boxed

## Omitted Data
| Field/File | Reason | Impact |
| --- | --- | --- |
| avg@16 dumps | 4x larger; quick evals are enough for behaviour analysis | can add later |
| v2 r1 / training rollouts | not needed for the first questions | can add later |

## Confirmation
- Approval mode: Docent account preference auto_approve_plans=True

## Sanity warnings accepted
- reasoning_embedded_as_text x32: false positives, answers contain the plain-prose phrase "reasoning:"; Ministral has no
  separate reasoning channel, so the full visible answer is the assistant text.
