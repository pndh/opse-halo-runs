"""OPSE v2 patch for Halo (competition branch): the four things run 1 lacked vs the paper's released config.
1. sdpg_sft_coef        weight of the hard-label term (0 = pure distillation, as OPSE)
2. sdpg_frozen_teacher  teacher pass with every PEFT adapter disabled = the frozen initial model (OPSE teacher_mode: frozen)
3. sdpg_topk + sdpg_vocab_clip  forward KL on the teacher's top-k + tail bins, each (token, bin) term clamped (OPSE: 100, 0.05)
4. sdpg_collapse_ratio  abort when the EMA of the student's NLL on its own rollouts exceeds ratio x its starting value
5. HALO_INIT_ADAPTER    env var: load an existing LoRA's weights after wrapping, so rounds continue ONE adapter on the base
Run from the Halo repo root. Idempotent: refuses to apply twice."""
import pathlib, sys

def edit(path, old, new, count=1):
    p = pathlib.Path(path); s = p.read_text()
    if new in s and old not in s:
        sys.exit(f"{path}: already patched")
    n = s.count(old)
    if n != count:
        sys.exit(f"{path}: expected {count} match(es) of {old[:70]!r}, found {n}")
    p.write_text(s.replace(old, new)); print("patched", path)

# 1-4: config fields + validation
edit("halo/configs/distillation.py",
'''    sdpg_beta_base: float = field(
        default=1.0, metadata={"help": "Base distillation coefficient beta_base (finite, >= 0; 0 drops the OPD term)."}
    )''',
'''    sdpg_sft_coef: float = field(
        default=1.0,
        metadata={"help": "Weight of the hard-label SFT term (L = coef*L_sft + beta*L_OPD + ...). 0 = pure distillation (OPSE)."},
    )
    sdpg_frozen_teacher: bool = field(
        default=False,
        metadata={"help": "Run the privileged teacher pass with every PEFT adapter disabled, so the teacher is the frozen "
                  "initial model (OPSE teacher_mode: frozen) instead of the live policy. Needs use_peft."},
    )
    sdpg_topk: int | None = field(
        default=None,
        metadata={"help": "Score the OPD divergence on the teacher's top-k tokens plus one tail bin (OPSE: 100)."},
    )
    sdpg_vocab_clip: float | None = field(
        default=None,
        metadata={"help": "Clamp each (token, bin) divergence term from above before the sum (OPSE jsd_token_clip: 0.05). "
                  "Needs sdpg_topk."},
    )
    sdpg_collapse_ratio: float = field(
        default=0.0,
        metadata={"help": "Abort when the EMA of sft_loss (the student's NLL on its own rollouts) exceeds this multiple "
                  "of its starting value (0 = off). A collapse alarm: run 1 went 0.25 -> 2.4 while the OPD loss fell."},
    )
    sdpg_beta_base: float = field(
        default=1.0, metadata={"help": "Base distillation coefficient beta_base (finite, >= 0; 0 drops the OPD term)."}
    )''')
edit("halo/configs/distillation.py",
'''        require_finite(type(self).__name__, ge=0, sdpg_beta_base=self.sdpg_beta_base)
''',
'''        require_finite(type(self).__name__, ge=0, sdpg_beta_base=self.sdpg_beta_base, sdpg_sft_coef=self.sdpg_sft_coef,
                       sdpg_collapse_ratio=self.sdpg_collapse_ratio)
        if self.sdpg_topk is not None and (not isinstance(self.sdpg_topk, int) or self.sdpg_topk < 1):
            raise ValueError(f"sdpg_topk must be a positive int or None, got {self.sdpg_topk!r}")
        if self.sdpg_vocab_clip is not None:
            require_finite(type(self).__name__, gt=0, sdpg_vocab_clip=self.sdpg_vocab_clip)
            if self.sdpg_topk is None:
                raise ValueError("sdpg_vocab_clip clamps the top-k + tail bins, so it needs sdpg_topk")
''')

# 3: clipped top-k divergence
edit("halo/trainers/distillation/divergences.py",
'''    loss_fn: Callable[..., torch.Tensor],
    topk: int,
) -> torch.Tensor:''',
'''    loss_fn: Callable[..., torch.Tensor],
    topk: int,
    vocab_clip: float | None = None,
) -> torch.Tensor:''')
edit("halo/trainers/distillation/divergences.py",
'''    student_logprobs, teacher_logprobs = teacher_topk_log_probs(student_logits, teacher_logits, topk, temperature)
    return temperature_rescaled(loss_fn(student_logprobs, teacher_logprobs, 1.0), temperature)''',
'''    student_logprobs, teacher_logprobs = teacher_topk_log_probs(student_logits, teacher_logits, topk, temperature)
    loss = loss_fn(student_logprobs, teacher_logprobs, 1.0)
    if vocab_clip is not None:
        if loss.dim() != student_logprobs.dim():
            raise ValueError("vocab_clip needs a divergence that returns per-(token, bin) terms")
        loss = loss.clamp(max=vocab_clip)  # per element, before the bin sum (OPSE/E2-OPSD clipped_kl)
    return temperature_rescaled(loss, temperature)''')
edit("halo/trainers/distillation/divergences.py",
'''    name: str, *, jsd_beta: float | None = None, topk: int | None = None
) -> Callable[..., torch.Tensor]:''',
'''    name: str, *, jsd_beta: float | None = None, topk: int | None = None, vocab_clip: float | None = None
) -> Callable[..., torch.Tensor]:''')
edit("halo/trainers/distillation/divergences.py",
'''    if topk is None:
        return loss_fn
    return functools.partial(teacher_topk_loss, loss_fn=loss_fn, topk=topk)''',
'''    if topk is None:
        if vocab_clip is not None:
            raise ValueError("vocab_clip needs topk")
        return loss_fn
    return functools.partial(teacher_topk_loss, loss_fn=loss_fn, topk=topk, vocab_clip=vocab_clip)''')

# 2 + 3: mixin wiring and frozen teacher pass
edit("halo/trainers/distillation/opd_term.py",
'''@contextmanager
def privileged_teacher_pass(model: torch.nn.Module) -> Iterator[None]:
    """eval() as well as no_grad: train-mode dropout would perturb the teacher target."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training:
            model.train()''',
'''@contextmanager
def privileged_teacher_pass(model: torch.nn.Module, frozen: bool = False) -> Iterator[None]:
    """eval() as well as no_grad: train-mode dropout would perturb the teacher target. ``frozen`` also disables every
    PEFT adapter for the pass, so the teacher is the frozen initial model rather than the live policy."""
    was_training = model.training
    model.eval()
    tuners = []
    if frozen:
        from peft.tuners.tuners_utils import BaseTunerLayer

        tuners = [m for m in model.modules() if isinstance(m, BaseTunerLayer) and not m.disable_adapters]
        if not tuners:
            raise RuntimeError("sdpg_frozen_teacher needs PEFT adapters on the model, and none are enabled")
        for m in tuners:
            m.enable_adapters(False)
    try:
        with torch.no_grad():
            yield
    finally:
        for m in tuners:
            m.enable_adapters(True)
        if was_training:
            model.train()''')
edit("halo/trainers/distillation/opd_term.py",
'''        self.sdpg_loss_fn = require_divergence(self.sdpg.sdpg_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)''',
'''        self.sdpg_loss_fn = require_divergence(
            self.sdpg.sdpg_loss,
            jsd_beta=self.sdpg.sdpg_jsd_beta,
            topk=self.sdpg.sdpg_topk,
            vocab_clip=self.sdpg.sdpg_vocab_clip,
        )''')

# 1, 2, 4: trainer
edit("halo/trainers/distillation/self_distillation.py",
'''            with privileged_teacher_pass(model):''',
'''            with privileged_teacher_pass(model, frozen=self.sdpg.sdpg_frozen_teacher):''', count=2)
edit("halo/trainers/distillation/self_distillation.py",
'''        loss = sft_loss
        metrics = {"sft_loss": sft_loss.detach()}''',
'''        loss = self.sdpg.sdpg_sft_coef * sft_loss
        metrics = {"sft_loss": sft_loss.detach()}
        if self.model.training and self.sdpg.sdpg_collapse_ratio > 0:
            self._collapse_alarm(float(sft_loss.detach()))''')
edit("halo/trainers/distillation/self_distillation.py",
'''    def _full_logits_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):''',
'''    def _collapse_alarm(self, nll: float) -> None:
        """Baseline = mean of the first 32 micro-batches' sft_loss; then an EMA (0.98). Raise once the EMA exceeds
        sdpg_collapse_ratio x baseline: the student no longer assigns its own rollouts their original likelihood."""
        st = self.__dict__.setdefault("_collapse_state", {"seen": [], "ema": None, "base": None})
        if st["base"] is None:
            st["seen"].append(nll)
            if len(st["seen"]) >= 32:
                st["base"] = st["ema"] = sum(st["seen"]) / len(st["seen"])
            return
        st["ema"] = 0.98 * st["ema"] + 0.02 * nll
        if st["ema"] > self.sdpg.sdpg_collapse_ratio * st["base"]:
            raise RuntimeError(
                f"COLLAPSE ALARM at step {self.state.global_step}: sft_loss EMA {st['ema']:.3f} > "
                f"{self.sdpg.sdpg_collapse_ratio} x baseline {st['base']:.3f}"
            )

    def _full_logits_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):''')

# 5: continue one adapter across rounds
edit("halo/model_loading/parallel/peft_setup.py",
'''    model = get_peft_model(model, peft_config)

    casted = ''',
'''    model = get_peft_model(model, peft_config)
    init_adapter = os.environ.get("HALO_INIT_ADAPTER")
    if init_adapter:  # OPSE rounds: continue the previous round's adapter on the unchanged base
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        result = set_peft_model_state_dict(model, load_file(os.path.join(init_adapter, "adapter_model.safetensors")))
        missing = [k for k in result.missing_keys if "lora_" in k]
        if missing or result.unexpected_keys:
            raise RuntimeError(f"HALO_INIT_ADAPTER {init_adapter}: missing {missing[:3]}, unexpected {result.unexpected_keys[:3]}")
        print(f"[opse] loaded adapter weights from {init_adapter}", flush=True)

    casted = ''')
p = pathlib.Path("halo/model_loading/parallel/peft_setup.py"); s = p.read_text()
if "\nimport os\n" not in s:
    p.write_text("import os\n" + s if not s.startswith('"""') else s.replace('"""\n', '"""\nimport os\n', 1) if False else "import os\n" + s)
print("done")
