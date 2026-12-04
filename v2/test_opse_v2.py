import sys, torch
sys.path.insert(0, "opse_ref")
from opse.distill.opsd_loss import add_tail_bucket, opsd_loss
from halo.trainers.distillation.divergences import require_divergence, _vocab_summed_divergence
from halo.trainers.distillation.opd_term import privileged_teacher_pass
torch.manual_seed(0)

# --- Test 1: our clipped top-100 + tail forward KL == OPSE reference (value and gradient) ---
V, N = 512, 64
s = (torch.randn(N, V) * 3).requires_grad_(); t = torch.randn(N, V) * 3 + torch.randn(N, V)
fn = require_divergence("forward_kl", topk=100, vocab_clip=0.05)
ours = _vocab_summed_divergence(fn, s, t, 1.0).mean()
g_ours, = torch.autograd.grad(ours, s)
s2 = s.detach().clone().requires_grad_()
sl, tl = s2.log_softmax(-1), t.log_softmax(-1)
idx = tl.topk(100, -1).indices
ss, tt = add_tail_bucket(sl.gather(-1, idx), tl.gather(-1, idx))
ref = opsd_loss(ss.unsqueeze(0), tt.unsqueeze(0), torch.ones(1, N), beta=0.0, vocab_clip=0.05)
g_ref, = torch.autograd.grad(ref, s2)
print(f"T1 loss ours={ours.item():.6f} ref={ref.item():.6f} |dgrad|max={(g_ours-g_ref).abs().max().item():.2e}")
assert abs(ours.item() - ref.item()) < 1e-5 and (g_ours - g_ref).abs().max() < 1e-5
unclipped = _vocab_summed_divergence(require_divergence("forward_kl", topk=100), s, t, 1.0).mean().item()
print(f"   clip matters: unclipped={unclipped:.4f} vs clipped={ours.item():.4f}")

# --- Test 2: frozen teacher == base model; adapters restored afterwards ---
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model
cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)
base = LlamaForCausalLM(cfg).eval(); x = torch.randint(0, 128, (2, 16))
with torch.no_grad(): base_logits = base(x).logits.clone()
pm = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "up_proj"]))
for n, p in pm.named_parameters():
    if "lora_B" in n: torch.nn.init.normal_(p, std=0.5)   # a trained adapter
pm.train()
with torch.no_grad(): live = pm(x).logits.clone()
with privileged_teacher_pass(pm, frozen=True): frozen = pm(x).logits.clone()
with torch.no_grad(): after = pm(x).logits.clone()
with privileged_teacher_pass(pm, frozen=False): old_teacher = pm(x).logits.clone()
print(f"T2 |frozen-base|={(frozen-base_logits).abs().max():.2e}  |live-base|={(live-base_logits).abs().max():.2e}  "
      f"|after-live|={(after-live).abs().max():.2e}  |old_teacher-base|={(old_teacher-base_logits).abs().max():.2e}  train_mode_restored={pm.training}")
assert (frozen - base_logits).abs().max() < 1e-5 and (live - base_logits).abs().max() > 1e-2 and (after - live).abs().max() < 1e-5 and pm.training
print("ALL TESTS PASSED")
