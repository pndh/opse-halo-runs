"""Add `sdpg_sft_coef` to Halo's self-distillation so the SFT term can be weighted (0 = pure OPD, as in OPSE)."""

p = "halo/configs/distillation.py"
s = open(p).read()
anchor = "    sdpg_beta_base: float = field("
assert s.count(anchor) == 1, "anchor not unique"
add = '''    sdpg_sft_coef: float = field(
        default=1.0,
        metadata={
            "help": "Weight of the hard-label SFT term in self-distillation (L = coef*L_sft + beta*L_OPD + ...). "
            "0 trains on the OPD term alone, as On-Policy Self-Evolution (OPSE) does over unfiltered student rollouts."
        },
    )
'''
if "sdpg_sft_coef" not in s:
    s = s.replace(anchor, add + anchor)
    old = "require_finite(type(self).__name__, ge=0, sdpg_beta_base=self.sdpg_beta_base)"
    assert s.count(old) == 1, "require_finite anchor"
    s = s.replace(old, "require_finite(type(self).__name__, ge=0, sdpg_beta_base=self.sdpg_beta_base, "
                       "sdpg_sft_coef=self.sdpg_sft_coef)")
    open(p, "w").write(s)

p = "halo/trainers/distillation/self_distillation.py"
s = open(p).read()
old = '        loss = sft_loss\n        metrics = {"sft_loss": sft_loss.detach()}'
if old in s:
    s = s.replace(old, '        loss = self.sdpg.sdpg_sft_coef * sft_loss\n        metrics = {"sft_loss": sft_loss.detach()}')
    open(p, "w").write(s)
print("patched")
