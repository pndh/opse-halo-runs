# OPSE v2 run log

Ministral-3-8B-Instruct-2512, LoRA r64/α128, frozen-base teacher with reference-solution hint, forward KL on the
teacher's top-100 tokens plus a tail bucket (each term clipped at 0.05), fresh rollouts from the current model every
round, lr 5e-6, grad clip 0.1. Runs on HF Jobs (1×H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), code from
the private dataset `pndhpndh/opse-v2` (`code/`), outputs synced back to `runs/<RUN>/`.

Halo base commit `f08583f` (competition branch). The patch is `halo_opse_v2.diff`; the same changes are committed on
branch `work` of `pndh/halo-private`.

## 2026-12-04: smoke tests and the bugs they found

Smoke test = 40 problems, 2 rounds, 2 samples per problem, 4 optimizer steps per round.

| # | Symptom | Cause | Fix | Cost |
|---|---|---|---|---|
| 1 | Setup check failed: `sdpg_frozen_teacher` missing | The image ships Halo 1.3.0 in `dist-packages`, which shadowed our patched clone | `PYTHONPATH=/halo` before any import; setup logs which `halo/__init__.py` loaded | ~20 s |
| 2 | vLLM missing, then the job hung for 1 h 45 min | The image sets `UV_SYSTEM_PYTHON=1`, so `uv pip install` ignored the venv. The bare `wait` then also waited on the `exec > >(tee ...)` process, which never exits | `uv pip install --python /venvs/vllm/bin/python` with `UV_SYSTEM_PYTHON=0`; wait only on the two setup PIDs (tested locally). The watcher now also stops on 20–45 min without a new log line | ~$9 |
| 3 | Each round silently started from a fresh adapter: round-1 vs round-2 `lora_A` cosine 0.002 | `HALO_INIT_ADAPTER` was read in `build_peft_model`, but the self-distillation trainer inherits TRL's `SFTTrainer`, which calls `peft.get_peft_model` itself | `load_init_adapter()` in `peft_setup.py`, called from `DistributedSelfDistillationTrainer.__init__` after `super().__init__()`, before the optimizer exists. CPU test: all 476 saved tensors land exactly in a model built from the training config | ~$1.5 |

Bug 3 would have made the full run meaningless: four independent 1-round runs instead of one 4-round run, with only
the last adapter evaluated.

### Smoke test 2 (all fixes in), job `6b130d8b5f905d980056aa4e`, 13 min

| Round | Completed rollouts | Mean tokens | Greedy repetition | sft_loss first → last |
|---|---|---|---|---|
| 1 (from base) | 62/80 (0.775) | 5,946 | 0.371 | 0.231 → 0.241 |
| 2 (from round-1 model) | 62/80 (0.775) | 6,071 | 0.044 | 0.282 → 0.243 |

Adapter continuation verified on the outputs: `[opse] loaded 476 adapter tensors from /work/r1/lora/checkpoint-4` in
the round-2 log; round-1 vs round-2 `lora_A` cosine 1.000; `lora_B` norm 0.034 → 0.138 (cosine 0.56 with round 1).

### Other observations
- `opd_loss` is sometimes slightly negative (−0.001). Expected: the 0.05 clip caps only positive per-bin terms, so the
  sum can go below zero. The OPSE reference loss does the same; `test_opse_v2.py` matches it exactly.
- The base model already scores 0.37 on the greedy-repetition check that aborts at 0.5, so the check has limited
  headroom. Round 2 dropped to 0.04.
- vLLM compiles FlashInfer kernels on every start (~2 min). `vllm download-kernels` in the venv would remove that; not
  worth a change mid-run.
- The round-1 smoke test ran with `learning_rate` warming up over 5 steps but only 4 steps, so it never reached 5e-6.
  The full run has ~15 steps per round.

## 2026-12-04: full run, job `6b131146dccc34da944ed47d`

Started 19:15 UTC. 4 rounds over the 158-problem pool, 4 samples per problem (632 rollouts per round), gradient
accumulation 32, warmup 5 steps in round 1 only. Then quick eval (avg@4, seed 17) of v2 and base, then full eval
(avg@16, seed 17). `RESUME=1`: a relaunch skips finished rounds and evals.

- Setup 19:15–19:16, round-1 rollouts from 19:16 (~14 min for 632 samples).
- About 27 min per round: rollouts 14 min, training 8–12 min, merge 1 min.

| Round | Rollouts from | Completed within 8k | Mean tokens | Greedy repetition | sft_loss first → last | opd_loss first → last |
|---|---|---|---|---|---|---|
| 1 | base | 528/632 (0.835) | 5,828 | 0.061 | 0.249 → 0.308 | −0.0005 → −0.0073 |
| 2 | round-1 model | 401/632 (0.634) | 5,982 | 0.015 | 0.418 → 0.558 | −0.0043 → −0.0094 |

**Cancelled at 20:05 UTC, during round-3 rollouts.** No bug, but a drift that sped up:
- `opd_loss` falls on every step and goes further below zero, while `sft_loss` (the model's NLL on its own samples)
  rises within and across rounds. That is run 1's collapse signature, about 5–10× slower so far.
- The round-1 model finishes far fewer answers within 8k tokens (84% → 63%). It isn't looping (repetition is down);
  it runs long.
- Likely mechanism (not yet proven): the 0.05 clip removes the gradient on tokens where the hinted teacher strongly
  disagrees, so the student can lower the loss by moving probability away from exactly those tokens, which are often
  its own sampled ones. The clipped sum then goes below zero while the real KL doesn't shrink.
- Gap in our safety net: the collapse alarm takes its baseline from the first 32 micro-batches of each round, so it
  can't see a drift that builds up across rounds.

Next: quick eval (avg@4) of base, round 1 and round 2 (job `6b131d515f905d980056ec3f`, `EVAL_ROUNDS="1 2"`) to see
whether the drift costs accuracy. If it does, v3 anchors the student: `sdpg_sft_coef` ≈ 0.1, or Halo's
`reference_kl_coef` to the base model, plus an alarm baseline carried across rounds.

### Quick eval of rounds 1–2 (avg@4, seed 17, max 16k tokens), job `6b131d515f905d980056ec3f`

| | AMC23 | AIME24 | AIME25 | AIME26 | HMMT26 | Avg |
|---|---|---|---|---|---|---|
| Base | 76.9 | 38.3 | 32.5 | 28.3 | 20.5 | **39.3** |
| Round 1 | 80.6 | 44.2 | 32.5 | 33.3 | 16.7 | **41.5** |
| Round 2 | 80.0 | 40.8 | 35.8 | 42.5 | 19.7 | **43.8** |

The drift has not cost accuracy so far: +2.2 after round 1, +4.5 after round 2. Base avg@4 here is 39.3 vs 40.4 in run 1
(same script and seed), so ~1–2 points is noise on this eval. Round 2's eval took 35 min vs 15–17 min for base and
round 1, because its answers are longer.

Then, in parallel (21:20 UTC): job `6b132e1c5f905d9800573046` resumes the full run for round 3 and quick-evals it
(`ROUNDS=3 QUICK_ONLY=1`); job `6b132e1c5f905d9800573048` runs avg@16 on base and round 2 (`RUN=eval16`).
Evals are now named by round (`r3_quick`, `r2`, ...), so a later resume can't reuse a stale result.


## Costs (HF credits on huynp2, H200 at $5/h)

| Job | Time | Result |
|---|---|---|
| smoke, attempt 1 | ~20 s | bug 1 |
| smoke, attempt 2 | 1 h 45 min | bug 2 (hang), cancelled |
| smoke, attempt 3 | 15 min | passed, but showed bug 3 |
| smoke 2 | 13 min | passed, continuation verified |
| full | 50 min | rounds 1–2 done, cancelled for drift |
| quick eval base, r1, r2 | 70 min | +2.2 / +4.5 over base |
| round 3 + quick eval; avg@16 base + r2 | running | |

About $12 spent before the full run.

## Open before submission
- The judges rerun our eval with 3 seeds; we report 1 so far.
- The rerun "installs nothing": our eval installs vLLM 0.34 into a venv. Check Halo's `halo:vllm-0.32.0` image.
- Contamination check: training pool vs AIME/HMMT/AMC eval items.
- General check (instruction following, knowledge, math, tool use) on base vs ours.
- Install the `halo-competition` GitHub App on `pndh/halo-private` and `pndh/halo`.

### Answer length (from the quick-eval dumps)

| | Median answer (chars) | Hit the 16k-token limit | Truncated answers that loop |
|---|---|---|---|
| Base | 14,104 | 2.1% | 2/14 |
| Round 1 | 15,604 | 6.6% | 2/43 |
| Round 2 | 29,198 | 29.9% | 0/195 |

The drift shows up as runaway length, not collapse: round 2's truncated answers are real reasoning that ran out of
room. Its +4.5 comes despite 30% truncation, so its finished answers are much more accurate, but it costs about twice
the tokens. The writeup reports length alongside accuracy.

## v3: OPSE with a length budget, job `6b133043dccc34da944f52ec` (from 21:30 UTC)

Same as v2 except: the frozen teacher's hint also asks for a concise solution (no restating, no re-checking correct
work), which the student never sees, so distillation has to build brevity into the model; and rollouts must finish
within 6k tokens instead of 8k (`train_v3.yaml`, `GEN_MAX=6144`). 2 rounds from base, then quick eval. Target:
v2-level accuracy at base-level length. Metrics: accuracy, tokens per answer, truncation, accuracy under an 8k budget.

Planned after v3: τ²-bench (airline/retail) for base, v2 round 2 and v3, to see whether the length growth carries over
to agentic tool use, and to cover the judges' tool-use check.
