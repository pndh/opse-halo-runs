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

### v2 round 3: stopped by the health check (21:38 UTC)
Rollouts from the round-2 model: only 158/632 (25%) finished within 8k tokens, mean 7,470 tokens, no looping. Without
length control, plain OPSE runs away in length within 3 rounds (84% → 63% → 25%). v2's final model is round 2.

### v3 results (job `6b133043dccc34da944f52ec`, resumed as `6b13375fdccc34da944f76a7`)
Round 2 first tripped the greedy-loop check (max repetition 0.64 on 3 greedy samples). Three is too few: the base model
already scored 0.37. The check now uses 16 greedy samples and aborts when more than 25% loop; every round's report is
saved before the checks run. On resume: 1/16 looping.

| v3 | Finished within 6k | Mean tokens | sft_loss first → last |
|---|---|---|---|
| Round 1 (from base) | 340/632 (0.538) | 5,173 | 0.259 → 0.319 |
| Round 2 (from round-1 model) | 409/632 (0.647) | 4,897 | 0.342 → 0.343 |

Completion rises and length falls across rounds, the opposite of v2.

### Quick eval comparison (avg@4, seed 17, 16k max)

| | AMC23 | AIME24 | AIME25 | AIME26 | HMMT26 | Avg | Median answer | Hit 16k |
|---|---|---|---|---|---|---|---|---|
| Base | 76.9 | 38.3 | 32.5 | 28.3 | 20.5 | **39.3** | 14.1k chars | 2.1% |
| v2 round 2 | 80.0 | 40.8 | 35.8 | 42.5 | 19.7 | **43.8** | 29.2k (2.1×) | 29.9% |
| **v3 round 2** | 82.5 | 50.0 | 36.7 | 42.5 | 20.5 | **46.4** | 20.7k (1.5×) | 16.7% |

Length adapts to difficulty: median chars on AMC 7.8k (base) → 8.4k (v3), on HMMT 15.3k → 31.0k (v2: 11.3k / 42.4k).

Next (22:50 UTC): avg@16 of v3 round 2 (job `6b1342945f905d98005784bf`), v3 rounds 3–4 (job
`6b134294dccc34da944f9edd`), and v4 (majority-vote shortest-answer selection, job `6b1330d95f905d9800573bcb`).

### 23:05 UTC: v3 round 3, v4, base avg@16

- **v3 round 3 stopped by the health check:** rollouts from the v3 round-2 model, 184/632 (29%) within 6k, mean 5,437
  tokens, no looping (0/16). The concise teacher holds length for one round, then it grows. v3's final model is round 2.
- **v4** (concise teacher + 8 samples, train only on the 3 shortest majority-agreeing rollouts; 77/158 problems had a
  majority in both rounds, 231 rows per round, kept rows ~30% shorter than all completed):

| | AMC23 | AIME24 | AIME25 | AIME26 | HMMT26 | Avg | Median answer | Hit 16k |
|---|---|---|---|---|---|---|---|---|
| v4 round 2 (avg@4) | 80.6 | 38.3 | 38.3 | 33.3 | 19.7 | **42.0** | 30.1k chars | 29.9% |

  Training on short answers did not make the model short: with `sdpg_sft_coef: 0`, the rollouts only choose *where*
  the KL is taken. Nothing trains the student to stop where they stop. Majority-agreeing problems also skew easy
  (77/158), so v4 saw fewer hard problems than v3.
- **Base avg@16 (seed 17): 39.4** (AMC 78.6, AIME24 36.0, AIME25 30.6, AIME26 31.9, HMMT 19.9). Paper: 38.7; run 1: 39.2.

### avg@16 (seed 17, 16k max), 00:32 UTC

| | AMC23 | AIME24 | AIME25 | AIME26 | HMMT26 | Avg | vs base | Eval time (1×H200) |
|---|---|---|---|---|---|---|---|---|
| Base | 78.6 | 36.0 | 30.6 | 31.9 | 19.9 | **39.4** | | 52 min |
| v2 round 2 | 83.6 | 42.1 | 36.7 | 40.0 | 19.7 | **44.4** | +5.0 | 2 h 09 min |
| v3 round 2 | 81.2 | 47.1 | 40.0 | 41.7 | 19.5 | **45.9** | **+6.5** | 1 h 42 min |

v3 round 2 is the best model so far. HMMT26 doesn't move for any variant.

## v5: v3 + `sdpg_sft_coef: 0.1`, job `6b135c515f905d980057fcff` (from 00:38 UTC)
A small SFT term on the student's own rollouts that finished within 6k, to teach it to stop where concise answers stop
and to anchor it to its own outputs. Up to 4 rounds from base; question: does it get past round 2 without the length
runaway that stopped v2 and v3?

## Monitoring (Dec 5)
- `log_round.py`: per-round row -> `$OUT/rounds.jsonl` (+ Trackio when `TRACKIO=1`). Health stage runs before training:
  stops (exit 3, last good round still gets evaluated) if completion < `LEN_ALARM` (0.6) x round 1 or greedy canaries finish
  < `CANARY_ALARM` (0.5) x round 1. Replayed on v3: would have stopped round 3 (0.29 vs 0.54) and evaluated round 2.
- `gen_round.py`: 16 greedy canaries at the full rollout budget (tokens, finished, answer), p50/p90 rollout length.
- Trackio local mode (hosted Gradio Space needs HF PRO, 402): DB in `$OUT/trackio`, synced every 5 min; view with
  `./monitor.sh RUN...`. Trainer per-step curves via `report_to: trackio`. `trackio freeze` later for a static writeup link.
- `MODEL_REPO` env picks the base model (for 3B/14B scaling).
- Smoke `smoke-mon` (job 6b137dfcdccc34da945099c1, ~13 min) verified all of it on the H200 image.
- HF billing check (Dec 5 02:30 UTC): $63.92 spent (767 H200 min), $86.08 left on the coupon.

- Docent: collection "OPSE math evals (avg@4)" https://docent.transluce.org/collection/c2d597ad-acc1-4715-b3b7-d51688a96d0a (2608 answers: base/v2/v3/v4 quick evals; script v2/docent/ingest_evals.py)
- Docent cut-off analysis (plan 656f1a9a): v2 cut-offs 50% repetitive reconsideration vs v3 32%; only 9% (v2) / 3% (v3) of cut-off answers had reached the gold answer.

## Dec 5 overnight: τ²-bench harness + self-rewarded GDPO (autonomous session)
### τ²-bench smoke (job 6b13badedccc34da94519f86, ~11 min H200 ≈ $1)
- Harness: tau2-bench @65e418b, agent = Ministral served by vLLM 0.34 (`--tool-call-parser mistral`, tool-call probe
  passes for base and v3), customer simulator AND tau2's judges = Meta Muse Spark 1.3 via api.meta.ai
  (`tau2_meta_patch.py` repoints the NL-assertion / communication / env-interface judges). Not comparable to the
  GPT-4.1 leaderboard; fine for base-vs-ours on identical settings. Script: `tau2_run.sh` (TAU2=1 mode).
- 2 tasks x 3 domains, 1 trial: base 4/6, v3 5/6 (far too small to compare pass rates).
- Signal worth following: same tool-call count (47 vs 46) but v3 writes 2.3x the agent text (43.2k vs 19.1k chars).
  The math length runaway transfers to tool use -> motivates the brevity reward below.
### Self-rewarded GDPO (label-free), new stage after OPSE
- Idea: OPSE made the model more accurate but longer than base. GDPO (arXiv 2601.05242) trains several rewards at once by
  normalizing each within the group before summing. Our three rewards need no labels: finish (stopped with \boxed{}),
  agree (matches the group's majority answer), brief (agree x (1 - tokens/max)). Brevity only pays when the answer agrees.
- Implementation: `gen_round.py --select gdpo` (rows for Halo offline GRPO), `gdpo_rounds.sh`, `train_gdpo.yaml`
  (offline GRPO, LoRA r64, loss_type grpo = no long-answer bias, z_norm, kl 0), job mode GDPO=1 starting from v3 r2 merged.
- Smoke 1 failed by my config (4k token cap, v3 needs ~5k+). Smoke 2 (24 problems x 4, 8k cap) passed end to end.
- v3's own rollouts finish only 31% at 8k tokens (the runaway), so the full run uses a 12k cap.
- Full run `gdpo1` (job 6b13bfc85f905d98005991af): 2 rounds x 158 problems x 8 samples, GA 64, quick eval after.
