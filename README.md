# OPSE on Ministral-3-8B — RunPod round 1 (2026-12-03/04)

Status: **round 1 collapsed** (trained model scores 0.0 on math; greedy output degenerates to `---`).

- Base (Ministral-3-8B-Instruct-2512): avg@4 seed17 = 40.4, avg@16 seed17 = 39.2 (paper: 38.7)
- Self-generated data: `runs/r1/` (1,143 valid synthesized problems + hints, 1,050 training rows)
- Root cause: Halo self-distillation uses the *live* (training) model + hint as teacher, not a frozen copy;
  with sft_coef 0, no reference KL and lr 1e-5 (10x paper), student and teacher drifted together
  (opd_loss 0.034 -> 0.005 while NLL on base rollouts 0.25 -> 2.4).
- Planned fix: disable LoRA adapter during teacher pass (frozen base teacher), abort if sft_loss doubles, smoke test first.
- `halo_patch.diff` against Halo commit in `halo_commit.txt`. Collapsed LoRA + raw eval dumps kept offline.
