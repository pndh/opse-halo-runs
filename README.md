# OPSE on Ministral-3-8B — RunPod round 1 (2026-12-03/04)

Status: **round 1 collapsed** (trained model scores 0.0 on math; greedy output degenerates to `---`).

- Base (Ministral-3-8B-Instruct-2512): avg@4 seed17 = 40.4, avg@16 seed17 = 39.2 (paper: 38.7)
- Self-generated data: `runs/r1/` (1,143 valid synthesized problems + hints, 1,050 training rows)
## Why it collapsed when the paper's run didn't

LoRA is not the explanation (if anything it limits how far weights can move). Our run differed from the
paper's released config (github.com/GasolSun36/OPSE, `configs/distill_qwen3_4b_instruct.yaml` +
`configs/distill_methods/opsd.yaml`) in four ways:

| | OPSE paper | Our run 1 |
|---|---|---|
| Teacher | `teacher_mode: frozen`, a shadow copy of the initial weights | the *live* training model + hint (Halo self_distill) |
| Loss | forward KL on teacher top-100 + tail, each term clipped at 0.05 | full-vocab forward KL, unclipped |
| Rollouts | on-policy, re-sampled from the current student each round | one fixed set of base-model rollouts (offline) |
| LR | 1e-6 (full FT) | 1e-5 (LoRA r64, alpha 128) |
| Grad clip | 0.1 | 0.1 (same) |

Most likely cause: the live teacher, which the paper explicitly avoids. With it, student and teacher
can drift together (opd_loss 0.034 -> 0.005 while the student's NLL on real base-rollout tokens went
0.25 -> 2.4). The unclipped loss and 10x LR probably made the drift faster. We haven't isolated which
difference matters most yet.

## Next run
Match the paper on all four: frozen teacher (LoRA disabled during the teacher pass), top-100 + clip if
Halo allows it, lower LR, on-policy rollouts if feasible. Abort automatically if sft_loss doubles.

`halo_patch.diff` is against the Halo commit in `halo_commit.txt`. The collapsed LoRA and raw eval dumps are kept offline.

## v2 (2026-12-04)

The fixed run lives in `v2/`. See [`v2/NOTES.md`](v2/NOTES.md) for the run log: smoke tests, the three bugs they caught, and the full run's progress.
