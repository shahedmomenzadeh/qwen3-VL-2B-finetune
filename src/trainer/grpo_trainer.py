import json
import math
import os
import random
import re
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import Trainer
from transformers.trainer import (
    PREFIX_CHECKPOINT_DIR,
    get_parameter_names,
    is_sagemaker_mp_enabled,
    logger,
)
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_utils import EvalLoopOutput

from dataset.data_utils import (
    apply_noisy_video_patches,
    mask_video_patches_for_papo,
    shuffle_video_temporal_order,
)
from train.reward_funcs import (
    PHASE_ID_TO_NAME,
    compute_rewards_batch,
    normalize_phase,
    normalize_phase_name,
)
from train.train_utils import get_peft_state_non_lora
from trainer.difficulty_cache import DifficultyCache

_TEMPORAL_QTYPES = {
    "boundary_detection",
    "temporal_localization",
    "contextual_phase_recognition",
}
_MCQ_QTYPES = {"step_identification", "visual_observation", "instrument_identification"}
_PHASE_QTYPES = {"timestamp_to_phase", "contextual_phase_recognition"}


def _build_luffy_json_trace(
    question_type: str,
    correct_answer: Any,
    reference_reasoning: str,
) -> Optional[str]:
    """Convert ground-truth answer + reference_reasoning into a valid RL JSON trace for LUFFY rescue."""
    qtype = (question_type or "").strip().lower()
    ref = re.sub(r"\s+", " ", str(reference_reasoning or "")).strip()
    if not ref:
        return None

    # Split reference reasoning into concise observation + reasoning sentences
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", ref) if s.strip()]
    if len(sents) >= 2:
        obs, reas = sents[0], " ".join(sents[1:])
    else:
        obs = sents[0]
        reas = "These visible surgical cues directly support the stated answer."
    if len(obs) < 10:
        obs = f"Surgical view shows: {obs}."
    if len(reas) < 10:
        reas = "This visual evidence confirms the target surgical answer."

    ans_obj: Any
    if qtype in _MCQ_QTYPES:
        letter = str(correct_answer or "").strip().upper()
        m = re.match(r"^([A-D])(?:\b|\)|\.|$)", letter)
        if not m:
            return None
        ans_obj = m.group(1)
    elif qtype in _PHASE_QTYPES:
        if isinstance(correct_answer, dict):
            pid = normalize_phase(correct_answer.get("phase_id", correct_answer.get("phase")))
            if pid is None:
                pid = normalize_phase_name(correct_answer.get("phase_name", ""))
        else:
            pid = normalize_phase(correct_answer) or normalize_phase_name(str(correct_answer))
        if pid is None:
            return None
        ans_obj = {"phase_id": pid, "phase_name": PHASE_ID_TO_NAME[pid]}
    elif qtype == "boundary_detection":
        if not isinstance(correct_answer, dict) or "timestamp" not in correct_answer:
            return None
        ans_obj = {"timestamp": round(float(correct_answer["timestamp"]), 2)}
    elif qtype == "temporal_localization":
        if not isinstance(correct_answer, dict) or "start" not in correct_answer or "end" not in correct_answer:
            return None
        s_t, e_t = float(correct_answer["start"]), float(correct_answer["end"])
        if s_t >= e_t:
            return None
        ans_obj = {"start": round(s_t, 2), "end": round(e_t, 2)}
    else:
        return None

    return json.dumps(
        {"observation": obs, "reasoning": reas, "answer": ans_obj},
        ensure_ascii=False,
    )


def _extract_predicted_timestamp(parsed: Optional[dict]) -> Optional[float]:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), dict):
        return None
    val = parsed["answer"].get("timestamp")
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _extract_predicted_phase(parsed: Optional[dict]) -> Optional[str]:
    if not isinstance(parsed, dict):
        return None
    ans = parsed.get("answer")
    if isinstance(ans, dict):
        pid = normalize_phase(ans.get("phase_id", ans.get("phase")))
        if pid is None:
            pid = normalize_phase_name(ans.get("phase_name", ""))
        return pid
    if isinstance(ans, str):
        return normalize_phase(ans) or normalize_phase_name(ans)
    return None


class QwenGRPOTrainer(Trainer):
    """
    SOTA RLVR Trainer for Qwen3-VL-2B supporting:
      - P0-1 fix: Frozen non-LoRA reference snapshot (visual.merger/DeepStack) when beta > 0.
      - P0-3 fix: KV-cached rollout generation (`use_cache=True` inside try/finally).
      - P0-5 fix: Dr. GRPO default (`advantage_scale="none"`) + hardened negative-penalty rewards.
      - P1-8 fix: Skips redundant `old_outputs` forward when `num_ppo_epochs==1` & `lora_dropout==0`.
      - P1-9 fix: Skips backward on degenerate zero-variance groups (when no rescue/KL/PAPO signal).
      - P1-13 fix: Autocast + KV-cached `prediction_step` with full per-task metrics & `eval_max_samples`.
      - P1-14 fix: Aggregates diagnostics across micro-slices & logs once per optimizer step.
      - Objectives: `sapo`, `dapo` (Clip-Higher), `gspo`, `cispo`, `grpo`, plus optional `Clip-Cov`.
      - Anti-collapse & grounding: GRESO (`DifficultyCache`), SSR + LUFFY (`f(p)=p/(p+gamma)`),
        annealed NoisyRollout, PAPO masked-video perception KL, Selective T-GRPO order contrast.
      - Full sampling controls (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`)
        and DAPO truncated-completion masking + soft overlong shaping.
    """

    _BLOCK_EXPAND_SPECS = (
        ("pixel_values_videos", "video_grid_lengths", "video_patch_lengths"),
        ("video_grid_thw", "video_grid_lengths", None),
        ("pixel_values", "image_grid_lengths", "image_patch_lengths"),
        ("image_grid_thw", "image_grid_lengths", None),
    )

    def __init__(self, *args, processing_class=None, difficulty_cache_path: Optional[str] = None, **kwargs):
        super(QwenGRPOTrainer, self).__init__(*args, **kwargs)
        self.processor = processing_class or getattr(self, "processing_class", None)

        # Core RLVR hyperparameters
        self.num_generations = max(1, int(getattr(self.args, "num_generations", 8)))
        self.max_completion_length = int(getattr(self.args, "max_completion_length", 512))
        self.beta = float(getattr(self.args, "beta", 0.0) or 0.0)
        self.rl_loss_type = str(getattr(self.args, "rl_loss_type", "sapo") or "sapo").strip().lower()
        # Legacy alias fallback
        if self.rl_loss_type not in {"sapo", "dapo", "gspo", "cispo", "grpo"}:
            legacy_lt = str(getattr(self.args, "liger_grpo_loss_type", "") or "").strip().lower()
            self.rl_loss_type = legacy_lt if legacy_lt in {"sapo", "dapo", "gspo", "cispo", "grpo"} else "sapo"
        self.loss_type = self.rl_loss_type

        self.sapo_tau_pos = float(getattr(self.args, "sapo_tau_pos", 1.0))
        self.sapo_tau_neg = float(getattr(self.args, "sapo_tau_neg", 1.05))
        self.epsilon_low = float(getattr(self.args, "epsilon_low", 0.2))
        self.epsilon_high = float(getattr(self.args, "epsilon_high", 0.28))
        self.advantage_scale = str(getattr(self.args, "advantage_scale", "none") or "none").strip().lower()
        self.num_ppo_epochs = max(1, int(getattr(self.args, "num_ppo_epochs", 1)))
        self.mask_truncated_completions = bool(getattr(self.args, "mask_truncated_completions", True))
        self.overlong_buffer_tokens = int(getattr(self.args, "overlong_buffer_tokens", 100))
        self.overlong_penalty_max = float(getattr(self.args, "overlong_penalty_max", 0.5))
        self.clip_cov_ratio = float(getattr(self.args, "clip_cov_ratio", 0.0) or 0.0)
        self.invalid_format_penalty = float(getattr(self.args, "invalid_format_penalty", -0.2))
        self.phase_dag_partial_credit = float(getattr(self.args, "phase_dag_partial_credit", 0.0) or 0.0)

        # Sampling params (previously parsed but ignored!)
        self.temperature = float(getattr(self.args, "temperature", 1.05))
        self.top_p = float(getattr(self.args, "top_p", 0.95))
        self.top_k = getattr(self.args, "top_k", None)
        self.min_p = getattr(self.args, "min_p", None)
        self.repetition_penalty = float(getattr(self.args, "repetition_penalty", 1.0) or 1.0)

        # Zero-variance & grounding knobs
        self.enable_greso = bool(getattr(self.args, "enable_greso", True))
        self.greso_easy_replay_prob = float(getattr(self.args, "greso_easy_replay_prob", 0.10))
        self.greso_ema_alpha = float(getattr(self.args, "greso_ema_alpha", 0.3))
        self.greso_min_obs_before_skip = max(1, int(getattr(self.args, "greso_min_obs_before_skip", 1) or 1))
        self.enable_luffy = bool(getattr(self.args, "enable_luffy", True))
        self.luffy_gamma = float(getattr(self.args, "luffy_gamma", 0.1))
        self.luffy_neg_adv_scale = max(0.0, min(1.0, float(getattr(self.args, "luffy_neg_adv_scale", 0.25))))
        self.enable_ssr = bool(getattr(self.args, "enable_ssr", True))
        self.noisy_rollout_prob = float(getattr(self.args, "noisy_rollout_prob", 0.5))
        self.papo_weight = float(getattr(self.args, "papo_weight", 0.0))
        self.papo_loss_mode = str(getattr(self.args, "papo_loss_mode", "margin") or "margin").strip().lower()
        self.papo_mask_ratio = float(getattr(self.args, "papo_mask_ratio", 0.6))
        self.t_grpo_bonus = float(getattr(self.args, "t_grpo_bonus", 0.25))
        self.t_grpo_mu = float(getattr(self.args, "t_grpo_mu", 0.8))
        self.eval_max_samples = int(getattr(self.args, "eval_max_samples", 0) or 0)

        self.use_vllm = bool(getattr(self.args, "use_vllm", False))
        if self.use_vllm:
            logger.warning(
                "use_vllm=True requested, but QwenGRPOTrainer runs KV-cached HF generate() "
                "(install/wire TRL vLLM server separately if multi-GPU vLLM rollout is desired)."
            )

        seed = int(getattr(self.args, "seed", 42) or 42)
        self._rng = random.Random(seed)

        # DifficultyCache for GRESO + SSR
        self.difficulty_cache_path = difficulty_cache_path or os.path.join(
            self.args.output_dir or ".", "difficulty_cache.json"
        )
        self.difficulty_cache = DifficultyCache(
            ema_alpha=self.greso_ema_alpha,
            easy_replay_prob=self.greso_easy_replay_prob,
            min_obs_before_skip=self.greso_min_obs_before_skip,
            seed=seed,
        )
        if self.difficulty_cache_path and os.path.exists(self.difficulty_cache_path):
            self.difficulty_cache.load(self.difficulty_cache_path)

        # P0-1 fix: snapshot initial non-LoRA trainable weights (merger/DeepStack) when beta > 0
        self._ref_non_lora_snapshot: Dict[str, torch.Tensor] = {}
        if self.beta > 1e-9 and getattr(self.args, "lora_enable", False):
            non_lora_init = get_peft_state_non_lora(
                self.model.named_parameters(), require_grad_only=True
            )
            if non_lora_init:
                self._ref_non_lora_snapshot = {k: v.clone().cpu() for k, v in non_lora_init.items()}
                logger.info(
                    "Snapshotted %d trainable non-LoRA ref tensors for frozen KL policy (P0-1 fix).",
                    len(self._ref_non_lora_snapshot),
                )
        elif self.beta > 1e-9 and not getattr(self.args, "lora_enable", False):
            logger.warning(
                "beta=%.4f > 0 in full-FT mode without a separate frozen ref model; "
                "set BETA=0.0 (DAPO/SAPO default) or use GRPO_MODE=lora for exact KL.",
                self.beta,
            )

        # Aggregated per-optimizer-step metrics buffer (P1-14 fix)
        self._metric_buf: Dict[str, List[float]] = defaultdict(list)
        self._eval_records_buf: List[Dict[str, Any]] = []
        self._current_scale_div: float = 1.0

    def save_difficulty_cache(self, path: Optional[str] = None) -> None:
        target = path or self.difficulty_cache_path
        if target:
            self.difficulty_cache.save(target)

    # ── Vision Block Expansion Helpers ───────────────────────────────────────

    def _block_expand_tensor(self, flat: torch.Tensor, grid_lens, patch_lens, G: int) -> torch.Tensor:
        lens = list(patch_lens) if patch_lens is not None else list(grid_lens)
        if sum(lens) != flat.shape[0]:
            raise ValueError(
                f"block_expand length mismatch: sum(lengths)={sum(lens)} != flat dim-0 {flat.shape[0]} (lengths={lens})"
            )
        blocks = torch.split(flat, lens, dim=0) if lens else []
        return torch.cat([b.repeat(G, *([1] * (b.dim() - 1))) for b in blocks], dim=0)

    def _expand_kwargs_for_generations(
        self,
        forward_kwargs: Dict[str, Any],
        inputs: Dict[str, Any],
        G: int,
        batch_size: int = 0,
    ) -> Dict[str, Any]:
        expanded: Dict[str, Any] = {}
        for k, v in forward_kwargs.items():
            spec = next((s for s in self._BLOCK_EXPAND_SPECS if s[0] == k), None)
            if spec is not None and isinstance(v, torch.Tensor):
                _, grid_key, patch_key = spec
                grid_lens = inputs.get(grid_key)
                patch_lens = inputs.get(patch_key) if patch_key else None
                if grid_lens is not None:
                    expanded[k] = self._block_expand_tensor(v, grid_lens, patch_lens, G)
                    continue
                if batch_size and v.shape[0] == batch_size:
                    expanded[k] = v.repeat_interleave(G, dim=0)
                    continue
                raise ValueError(
                    f"cannot expand '{k}' ({v.shape[0]} rows, batch {batch_size}): no '{grid_key}' metadata"
                )
            elif k == "second_per_grid_ts" and isinstance(v, list):
                lens = inputs.get("second_per_grid_lengths")
                if lens is not None:
                    out = []
                    idx = 0
                    for n in lens:
                        out.extend(v[idx : idx + n] * G)
                        idx += n
                    expanded[k] = out
                else:
                    out = []
                    for item in v:
                        out.extend([item] * G)
                    expanded[k] = out
            elif isinstance(v, torch.Tensor):
                expanded[k] = v.repeat_interleave(G, dim=0)
            elif isinstance(v, list):
                out = []
                for item in v:
                    out.extend([item] * G)
                expanded[k] = out
            else:
                expanded[k] = v
        return expanded

    @contextmanager
    def _frozen_reference_context(self, model):
        """Temporarily restore frozen LoRA-disabled base + initial non-LoRA merger weights (P0-1)."""
        saved_live: Dict[str, torch.Tensor] = {}
        param_map = dict(model.named_parameters()) if self._ref_non_lora_snapshot else {}
        ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
        try:
            with ctx:
                if self._ref_non_lora_snapshot:
                    for name, ref_tensor in self._ref_non_lora_snapshot.items():
                        if name in param_map:
                            p = param_map[name]
                            saved_live[name] = p.data.detach().clone()
                            p.data.copy_(ref_tensor.to(device=p.device, dtype=p.dtype))
                yield
        finally:
            for name, live_tensor in saved_live.items():
                param_map[name].data.copy_(live_tensor)

    # ── Optimizer & Checkpointing ────────────────────────────────────────────

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model
        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [
                    name for name, _ in opt_model.named_parameters() if "visual" in name and "merger" not in name
                ]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters()
                            if n in decay_parameters and n not in special_lr_parameters and p.requires_grad
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters()
                            if n not in decay_parameters and n not in special_lr_parameters and p.requires_grad
                        ],
                        "weight_decay": 0.0,
                    },
                ]
                if visual_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [
                                    p for n, p in opt_model.named_parameters()
                                    if n in decay_parameters and n in visual_parameters and p.requires_grad
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                            },
                            {
                                "params": [
                                    p for n, p in opt_model.named_parameters()
                                    if n not in decay_parameters and n in visual_parameters and p.requires_grad
                                ],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                            },
                        ]
                    )
                if merger_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [
                                    p for n, p in opt_model.named_parameters()
                                    if n in decay_parameters and n in merger_parameters and p.requires_grad
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                            },
                            {
                                "params": [
                                    p for n, p in opt_model.named_parameters()
                                    if n not in decay_parameters and n in merger_parameters and p.requires_grad
                                ],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                            },
                        ]
                    )
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if n in decay_parameters and p.requires_grad],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if n not in decay_parameters and p.requires_grad],
                        "weight_decay": 0.0,
                    },
                ]
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)

        if self.args.should_save:
            self.difficulty_cache.save(os.path.join(output_dir, "difficulty_cache.json"))
            self.save_difficulty_cache()
            if getattr(self.args, "lora_enable", False):
                non_lora = get_peft_state_non_lora(self.model.named_parameters(), require_grad_only=True)
                if non_lora:
                    torch.save(non_lora, os.path.join(output_dir, "non_lora_state_dict.bin"))
                cfg = getattr(getattr(self.model, "base_model", None), "config", None) or getattr(self.model, "config", None)
                if cfg is not None and hasattr(cfg, "to_json_file"):
                    cfg.to_json_file(os.path.join(output_dir, "config.json"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        non_lora_path = os.path.join(resume_from_checkpoint, "non_lora_state_dict.bin")
        if os.path.exists(non_lora_path):
            logger.info("Loading non-LoRA state dict from %s...", non_lora_path)
            try:
                non_lora_trainables = torch.load(non_lora_path, map_location="cpu", weights_only=True)
            except TypeError:
                non_lora_trainables = torch.load(non_lora_path, map_location="cpu")
            if non_lora_trainables:
                target_model = model if model is not None else self.model
                load_result = target_model.load_state_dict(non_lora_trainables, strict=False)
                if load_result.unexpected_keys:
                    stripped = {(k[11:] if k.startswith("base_model.") else k): v for k, v in non_lora_trainables.items()}
                    target_model.load_state_dict(stripped, strict=False)

        dc_path = os.path.join(resume_from_checkpoint, "difficulty_cache.json")
        if os.path.exists(dc_path):
            self.difficulty_cache.load(dc_path)

    # ── Metrics Accumulation (P1-14: log once per optimizer step) ────────────

    def _record_metric(self, key: str, val: float) -> None:
        if math.isfinite(float(val)):
            self._metric_buf[key].append(float(val))

    def _flush_metric_buf(self) -> Dict[str, float]:
        if not self._metric_buf:
            return {}
        averaged = {k: sum(vs) / len(vs) for k, vs in self._metric_buf.items() if vs}
        dc_stats = self.difficulty_cache.stats()
        for k, v in dc_stats.items():
            averaged[f"greso/{k}"] = v
        self._metric_buf.clear()
        return averaged

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        if self._metric_buf and not any(k.startswith("eval_") for k in logs):
            merged = self._flush_metric_buf()
            merged.update(logs)
            logs = merged
        if start_time is not None:
            try:
                return super().log(logs, start_time=start_time)
            except TypeError:
                return super().log(logs)
        return super().log(logs)

    # ── Core Training Step with Micro-Prompt Slicing ─────────────────────────

    def training_step(self, model, inputs, num_items_in_batch=None):
        prompt_count = inputs["prompt_input_ids"].shape[0]
        micro = max(1, int(getattr(self.args, "grpo_micro_prompts", 1) or 1))
        micro = min(micro, prompt_count)

        gas = getattr(self, "current_gradient_accumulation_steps", None)
        if gas is None:
            gas = getattr(self.args, "gradient_accumulation_steps", 1) or 1

        if micro >= prompt_count:
            loss = self._run_slice_training(model, self._prepare_inputs(inputs), scale_div=float(gas))
            return loss

        inputs = self._prepare_inputs(inputs)
        model.train()
        num_slices = (prompt_count + micro - 1) // micro

        lens_map = {
            "pixel_values_videos": inputs.get("video_patch_lengths"),
            "video_grid_thw": inputs.get("video_grid_lengths"),
            "pixel_values": inputs.get("image_patch_lengths"),
            "image_grid_thw": inputs.get("image_grid_lengths"),
            "second_per_grid_ts": inputs.get("second_per_grid_lengths"),
        }
        starts_map = {}
        for key, lens in lens_map.items():
            if lens is None or key not in inputs:
                continue
            starts = [0]
            for n in lens:
                starts.append(starts[-1] + int(n))
            starts_map[key] = starts

        total = None
        for s in range(num_slices):
            lo = s * micro
            hi = min(lo + micro, prompt_count)
            sl = slice(lo, hi)
            sub = {}
            for k, v in inputs.items():
                if k in starts_map:
                    a, b = starts_map[k][lo], starts_map[k][hi]
                    sub[k] = v[a:b]
                elif isinstance(v, torch.Tensor) and v.shape[0] == prompt_count:
                    sub[k] = v[sl]
                elif isinstance(v, list) and len(v) == prompt_count:
                    sub[k] = v[sl]
                else:
                    sub[k] = v

            slice_loss = self._run_slice_training(model, sub, scale_div=float(num_slices * gas))
            if slice_loss is not None:
                total = slice_loss.detach() if total is None else total + slice_loss.detach()

        return total if total is not None else torch.tensor(0.0, device=self.args.device)

    def _zero_grad_dummy_loss(self, model, device: torch.device) -> torch.Tensor:
        """
        Return a zero-valued graph-attached fp32 scalar touching every trainable parameter
        AFTER running a minimal 2-token text-only forward through the DDP wrapper so
        DDP's reducer (`prepare_for_backward`) is armed on GRESO / zero-variance skipped
        slices. This prevents NCCL allreduce deadlocks across ranks under multi-GPU DDP
        and ensures accumulated GAS gradients are synced properly.
        """
        model.train()
        tok = getattr(self, "processor", None)
        if tok is not None and hasattr(tok, "tokenizer"):
            tok = tok.tokenizer
        tok_id = None
        if tok is not None:
            for attr in ("eos_token_id", "pad_token_id"):
                val = getattr(tok, attr, None)
                if isinstance(val, (list, tuple)) and val:
                    val = val[0]
                if val is not None and int(val) >= 0:
                    tok_id = int(val)
                    break
        if tok_id is None:
            tok_id = 0

        dummy_ids = torch.full((1, 2), tok_id, dtype=torch.long, device=device)
        dummy_mask = torch.ones((1, 2), dtype=torch.long, device=device)

        compute_dtype = (
            torch.bfloat16 if getattr(self.args, "bf16", False)
            else (torch.float16 if getattr(self.args, "fp16", False) else torch.float32)
        )
        use_autocast = getattr(self.args, "bf16", False) or getattr(self.args, "fp16", False)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=compute_dtype)
            if use_autocast and torch.cuda.is_available() and device.type == "cuda"
            else nullcontext()
        )

        with autocast_ctx:
            out = model(input_ids=dummy_ids, attention_mask=dummy_mask, use_cache=False)

        if hasattr(out, "logits") and out.logits is not None:
            dummy = out.logits[:, :1, :1].float().sum() * 0.0
        elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
            dummy = out[0].reshape(-1)[0].float() * 0.0
        else:
            dummy = None

        for p in model.parameters():
            if p.requires_grad:
                term = p.reshape(-1)[0].float() * 0.0
                dummy = term if dummy is None else dummy + term
        if dummy is None:
            return torch.tensor(0.0, device=device)
        return dummy

    def _run_slice_training(self, model, inputs, scale_div: float = 1.0) -> torch.Tensor:
        self._current_scale_div = max(float(scale_div), 1.0)
        try:
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
                if loss is None:
                    loss = torch.tensor(0.0, device=self.args.device)
                if loss.requires_grad:
                    scaled = loss / self._current_scale_div
                    self.accelerator.backward(scaled)
                    return scaled.detach()
                # Zero-variance / GRESO-skipped slice (P1-9 fix):
                # On single GPU skip backward completely; on multi-GPU DDP run zero-grad
                # dummy backward so every rank participates in NCCL gradient allreduce.
                if getattr(self.args, "world_size", 1) > 1:
                    self.accelerator.backward(self._zero_grad_dummy_loss(model, self.args.device))
                return loss.detach()
        finally:
            self._current_scale_div = 1.0

    # ── Helpers for Logprobs, Masks, Advantages, and RLVR Losses ─────────────

    def _compute_completion_mask(
        self,
        completion_ids: torch.Tensor,
        pad_token_id: int,
        eos_token_id: Optional[Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (completion_mask, is_truncated_per_seq)."""
        bsz, comp_len = completion_ids.shape
        device = completion_ids.device
        if comp_len == 0:
            return (
                torch.zeros((bsz, 0), dtype=torch.float32, device=device),
                torch.zeros((bsz,), dtype=torch.bool, device=device),
            )

        pad_mask = (completion_ids != pad_token_id).float()
        if eos_token_id is None:
            is_trunc = pad_mask.sum(dim=-1) >= self.max_completion_length
            return pad_mask, is_trunc

        if isinstance(eos_token_id, (list, tuple, set)):
            is_eos = torch.zeros_like(completion_ids, dtype=torch.bool)
            for eid in eos_token_id:
                is_eos = is_eos | (completion_ids == int(eid))
        else:
            is_eos = completion_ids == int(eos_token_id)

        eos_cumsum = is_eos.cumsum(dim=-1)
        eos_mask = ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)).float()
        comp_mask = pad_mask * eos_mask
        has_eos = is_eos.any(dim=-1)
        is_trunc = (~has_eos) & (comp_len >= self.max_completion_length)
        return comp_mask, is_trunc

    def _forward_per_token_logps(
        self,
        model,
        generated_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        shift_labels: torch.Tensor,
        completion_mask: torch.Tensor,
        comp_len: int,
        forward_kwargs: Dict[str, Any],
        autocast_ctx,
    ) -> torch.Tensor:
        if comp_len <= 0:
            return torch.zeros((generated_ids.shape[0], 0), dtype=torch.float32, device=generated_ids.device)
        logits_to_keep = comp_len + 1
        with autocast_ctx:
            outputs = model(
                input_ids=generated_ids,
                attention_mask=full_attention_mask,
                logits_to_keep=logits_to_keep,
                **forward_kwargs,
            )
        logits = outputs.logits
        shift_logits = logits[:, :-1, :].contiguous()
        log_probs = F.log_softmax(shift_logits.float(), dim=-1)
        per_token_logps = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        return per_token_logps * completion_mask

    def _compute_advantages(
        self,
        rewards_grouped: torch.Tensor,
        std_mask: torch.Tensor,
        prompt_ids: Sequence[str],
    ) -> torch.Tensor:
        """Compute group-relative advantages supporting Dr. GRPO (`none`), `batch`, and `group`."""
        group_means = rewards_grouped.mean(dim=-1, keepdim=True)
        group_stds = rewards_grouped.std(dim=-1, keepdim=True, unbiased=rewards_grouped.shape[-1] > 1)
        centered = rewards_grouped - group_means

        if self.advantage_scale == "none":
            # Dr. GRPO unbiased estimator: no std division (eliminates P0-5 amplification & difficulty bias!)
            return torch.where(std_mask, centered, torch.zeros_like(centered))

        if self.advantage_scale == "batch":
            flat_std = rewards_grouped.std(unbiased=False)
            if flat_std > 1e-6:
                return torch.where(std_mask, centered / (flat_std + 1e-4), torch.zeros_like(centered))
            # Optional historical EMA fallback when batch is uniform
            return torch.zeros_like(centered)

        # Legacy group std-normalization (guarded against tiny std)
        return torch.where(
            std_mask,
            centered / (group_stds + 1e-4),
            torch.zeros_like(centered),
        )

    def _compute_rlvr_token_loss(
        self,
        per_token_logps: torch.Tensor,
        old_per_token_logps: torch.Tensor,
        advantages: torch.Tensor,
        completion_mask: torch.Tensor,
        luffy_row_mask: torch.Tensor,
        row_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes per-token RLVR policy loss for `sapo`, `dapo`, `gspo`, `cispo`, or `grpo`,
        with optional Clip-Cov detachment, per-row GRESO weighting, and LUFFY off-policy
        shaping f(p) = p/(p+gamma).
        """
        device = per_token_logps.device
        adv_exp = advantages.unsqueeze(-1)  # (BG, 1)
        log_diff = torch.clamp(per_token_logps - old_per_token_logps, min=-20.0, max=20.0)
        ratio = torch.exp(log_diff)
        eps_l = self.epsilon_low
        eps_h = self.epsilon_high

        # Standard on-policy loss term per token
        if self.rl_loss_type == "sapo":
            tau = torch.where(
                adv_exp >= 0.0,
                torch.full_like(adv_exp, self.sapo_tau_pos),
                torch.full_like(adv_exp, self.sapo_tau_neg),
            )
            gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau.clamp_min(1e-4))
            on_policy_tok_loss = -gate * adv_exp
        elif self.rl_loss_type == "gspo":
            seq_len = completion_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            seq_log_ratio = torch.clamp((log_diff * completion_mask).sum(dim=-1, keepdim=True) / seq_len, -10.0, 10.0)
            s_ratio = torch.exp(seq_log_ratio)
            surr1 = s_ratio * adv_exp
            surr2 = torch.clamp(s_ratio, 1.0 - eps_l, 1.0 + eps_h) * adv_exp
            on_policy_tok_loss = -torch.min(surr1, surr2).expand_as(per_token_logps)
        elif self.rl_loss_type == "cispo":
            clipped_w = torch.clamp(ratio.detach(), 1.0 - eps_l, 1.0 + eps_h)
            on_policy_tok_loss = -clipped_w * adv_exp * per_token_logps
        elif self.rl_loss_type == "grpo":
            surr1 = ratio * adv_exp
            surr2 = torch.clamp(ratio, 1.0 - eps_l, 1.0 + eps_l) * adv_exp
            on_policy_tok_loss = -torch.min(surr1, surr2)
        else:
            # DAPO Clip-Higher
            surr1 = ratio * adv_exp
            surr2 = torch.clamp(ratio, 1.0 - eps_l, 1.0 + eps_h) * adv_exp
            on_policy_tok_loss = -torch.min(surr1, surr2)

        # LUFFY off-policy policy shaping on rescued teacher/SSR traces:
        # detach denominator so dL/d(log p) = -(p / (p + gamma)) * A instead of -(gamma*p/(p+gamma)^2) * A
        if luffy_row_mask.any():
            p_cur = torch.exp(torch.clamp(per_token_logps, max=0.0))
            gamma = max(1e-4, self.luffy_gamma)
            luffy_tok_loss = -(p_cur / (p_cur.detach() + gamma)) * adv_exp.clamp_min(0.0)
            tok_loss = torch.where(luffy_row_mask.unsqueeze(-1), luffy_tok_loss, on_policy_tok_loss)
        else:
            tok_loss = on_policy_tok_loss

        # Clip-Cov (arXiv:2505.22617): detach grad on top fraction of high Cov(logp, A) tokens
        pg_mask = completion_mask
        clip_cov_frac = 0.0
        if self.clip_cov_ratio > 0.0 and completion_mask.sum() > 8:
            with torch.no_grad():
                m_bool = completion_mask.bool()
                lp_v = per_token_logps.detach()[m_bool]
                a_v = adv_exp.expand_as(per_token_logps).detach()[m_bool]
                cov_all = torch.zeros_like(per_token_logps)
                cov_v = (lp_v - lp_v.mean()) * (a_v - a_v.mean())
                cov_all[m_bool] = cov_v
                k = max(1, int(self.clip_cov_ratio * lp_v.numel()))
                thresh = torch.topk(cov_v, k).values.min()
                drop_grad = (cov_all >= thresh) & (cov_all > 0.0) & m_bool
                pg_mask = completion_mask * (~drop_grad).float()
                clip_cov_frac = float(drop_grad.float().sum().item() / max(1.0, completion_mask.sum().item()))

        if row_weights is not None:
            w_exp = row_weights.to(device=device, dtype=pg_mask.dtype).unsqueeze(-1)
            weighted_mask = pg_mask * w_exp
            denom = weighted_mask.sum().clamp_min(1.0)
            policy_loss = (tok_loss * weighted_mask).sum() / denom
        else:
            denom = pg_mask.sum().clamp_min(1.0)
            policy_loss = (tok_loss * pg_mask).sum() / denom

        with torch.no_grad():
            valid_ratio = ratio[completion_mask.bool()] if completion_mask.sum() > 0 else ratio.view(-1)
            if valid_ratio.numel() > 0:
                clipped = (valid_ratio < 1.0 - eps_l) | (valid_ratio > 1.0 + eps_h)
                stats = {
                    "ratio_mean": float(valid_ratio.mean().item()),
                    "ratio_std": float(valid_ratio.std(unbiased=False).item()),
                    "clip_fraction": float(clipped.float().mean().item()),
                    "clip_cov_fraction": clip_cov_frac,
                }
            else:
                stats = {"ratio_mean": 1.0, "ratio_std": 0.0, "clip_fraction": 0.0, "clip_cov_fraction": 0.0}

        return policy_loss, stats

    # ── Main Compute Loss (Rollout + Scoring + Zero-Var Rescue + RLVR Update) ──

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        device = self.args.device
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id

        prompt_input_ids = inputs["prompt_input_ids"].to(device)
        prompt_attention_mask = inputs["prompt_attention_mask"].to(device)
        prompt_mm_token_type_ids = inputs.get("prompt_mm_token_type_ids")
        if prompt_mm_token_type_ids is not None:
            prompt_mm_token_type_ids = prompt_mm_token_type_ids.to(device)

        batch_size = prompt_input_ids.shape[0]
        G = self.num_generations

        correct_answers = list(inputs.get("correct_answers", [""] * batch_size))
        question_types = list(inputs.get("question_types", [""] * batch_size))
        reference_reasonings = list(inputs.get("reference_reasonings", [""] * batch_size))
        sample_ids = [str(s) for s in inputs.get("sample_ids", [f"s_{i}" for i in range(batch_size)])]
        durations_sec = list(inputs.get("durations_sec", [None] * batch_size))

        # ── GRESO Pre-Rollout Filtering (supports any batch_size >= 1) ───────
        greso_prompt_skips = [False] * batch_size
        greso_prompt_weights = [1.0] * batch_size
        if self.enable_greso:
            for bi in range(batch_size):
                sk, w = self.difficulty_cache.should_skip_or_weight(sample_ids[bi], rng=self._rng)
                greso_prompt_skips[bi] = bool(sk)
                greso_prompt_weights[bi] = 0.0 if sk else float(w)
            skip_frac = sum(1.0 for sk in greso_prompt_skips if sk) / max(1, batch_size)
            self._record_metric("greso_skipped_frac", skip_frac)
            if all(greso_prompt_skips):
                return torch.tensor(0.0, device=device)

        greso_row_weights = torch.tensor(
            [w for w in greso_prompt_weights for _ in range(G)],
            dtype=torch.float32,
            device=device,
        )
        active_prompt_mask = torch.tensor(
            [not sk for sk in greso_prompt_skips],
            dtype=torch.bool,
            device=device,
        )

        forward_kwargs: Dict[str, Any] = {}
        has_video = "pixel_values_videos" in inputs
        if has_video:
            forward_kwargs["pixel_values_videos"] = inputs["pixel_values_videos"].to(device)
            forward_kwargs["video_grid_thw"] = inputs["video_grid_thw"].to(device)
        elif "pixel_values" in inputs:
            forward_kwargs["pixel_values"] = inputs["pixel_values"].to(device)
            forward_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)
        if "second_per_grid_ts" in inputs:
            forward_kwargs["second_per_grid_ts"] = inputs["second_per_grid_ts"]

        compute_dtype = (
            torch.bfloat16 if getattr(self.args, "bf16", False)
            else (torch.float16 if getattr(self.args, "fp16", False) else torch.float32)
        )
        use_autocast = getattr(self.args, "bf16", False) or getattr(self.args, "fp16", False)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=compute_dtype)
            if use_autocast and torch.cuda.is_available()
            else nullcontext()
        )

        # ── Step 1: KV-Cached Rollout Generation (+ optional NoisyRollout) ───
        model.eval()
        expanded_clean_kwargs = self._expand_kwargs_for_generations(forward_kwargs, inputs, G, batch_size)
        gen_vision_kwargs = dict(expanded_clean_kwargs)

        # Annealed NoisyRollout: perturb half of group rollouts during generate() only
        noisy_applied = False
        if has_video and G >= 2 and self.noisy_rollout_prob > 0.0:
            max_steps = max(1, int(getattr(self.state, "max_steps", 1000) or 1000))
            frac = min(1.0, float(self.state.global_step) / float(max_steps))
            p_eff = self.noisy_rollout_prob * max(0.2, 1.0 - 0.7 * frac)
            if self._rng.random() < p_eff:
                pvv = gen_vision_kwargs["pixel_values_videos"]
                vthw = gen_vision_kwargs["video_grid_thw"]
                # Perturb second half of rows per prompt block
                total_rows = pvv.shape[0]
                half_idx = G // 2
                v_lens = inputs.get("video_patch_lengths") or [total_rows // max(1, batch_size * G)] * (batch_size * G)
                g_lens = inputs.get("video_grid_lengths") or [1] * batch_size
                if len(v_lens) == batch_size:
                    pert = pvv.clone()
                    offset = 0
                    g_off = 0
                    for bi in range(batch_size):
                        blk_p = int(v_lens[bi])
                        blk_g = int(g_lens[bi])
                        for gi in range(G):
                            if gi >= half_idx and offset + blk_p <= pert.shape[0]:
                                pert[offset : offset + blk_p] = apply_noisy_video_patches(
                                    pert[offset : offset + blk_p],
                                    vthw[g_off : g_off + blk_g],
                                )
                            offset += blk_p
                            g_off += blk_g
                    gen_vision_kwargs["pixel_values_videos"] = pert
                    noisy_applied = True

        gen_kwargs: Dict[str, Any] = {
            "input_ids": prompt_input_ids.repeat_interleave(G, dim=0),
            "attention_mask": prompt_attention_mask.repeat_interleave(G, dim=0),
            "max_new_tokens": self.max_completion_length,
            "do_sample": self.temperature > 0.0,
            "temperature": max(1e-4, self.temperature),
            "top_p": self.top_p,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,  # P0-3 fix: 10x-30x faster rollouts!
        }
        if self.top_k is not None and int(self.top_k) > 0:
            gen_kwargs["top_k"] = int(self.top_k)
        if self.min_p is not None and float(self.min_p) > 0.0:
            gen_kwargs["min_p"] = float(self.min_p)
        if self.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = self.repetition_penalty
        if prompt_mm_token_type_ids is not None:
            gen_kwargs["mm_token_type_ids"] = prompt_mm_token_type_ids.repeat_interleave(G, dim=0)
        gen_kwargs.update(gen_vision_kwargs)

        unwrapped_model = self.accelerator.unwrap_model(model)
        prev_use_cache = getattr(unwrapped_model.config, "use_cache", False)
        unwrapped_model.config.use_cache = True
        try:
            with torch.no_grad(), autocast_ctx:
                generated_ids = unwrapped_model.generate(**gen_kwargs)
        finally:
            unwrapped_model.config.use_cache = prev_use_cache

        if getattr(self.args, "bits", 16) in (4, 8) and torch.cuda.is_available():
            torch.cuda.empty_cache()

        prompt_len = prompt_input_ids.shape[1]
        completion_ids = generated_ids[:, prompt_len:]
        completion_texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        # Compute token lengths per completion (before optional rescue replacement)
        comp_mask_raw, _ = self._compute_completion_mask(completion_ids, pad_id, eos_id)
        comp_tok_lens = [int(x) for x in comp_mask_raw.sum(dim=-1).tolist()]

        # ── Step 2: Hardened Deterministic Rewards ───────────────────────────
        exp_gold, exp_qt, exp_dur = [], [], []
        for ans, qt, dur in zip(correct_answers, question_types, durations_sec):
            exp_gold.extend([ans] * G)
            exp_qt.extend([qt] * G)
            exp_dur.extend([dur] * G)

        reward_dicts = compute_rewards_batch(
            predictions=completion_texts,
            task_types=exp_qt,
            ground_truths=exp_gold,
            durations_sec=exp_dur,
            invalid_format_penalty=self.invalid_format_penalty,
            comp_tokens_list=comp_tok_lens,
            max_comp_tokens=self.max_completion_length,
            overlong_buffer_tokens=self.overlong_buffer_tokens,
            overlong_penalty_max=self.overlong_penalty_max,
            phase_dag_partial_credit=self.phase_dag_partial_credit,
        )

        # ── Step 3: Update DifficultyCache + SSR / LUFFY All-Fail Rescue ─────
        luffy_row_mask = torch.zeros((batch_size * G,), dtype=torch.bool, device=device)
        rescued_count = 0
        ssr_used = 0
        luffy_used = 0
        modified_comp_ids = False
        new_comp_rows: List[torch.Tensor] = [completion_ids[r] for r in range(batch_size * G)]

        for bi in range(batch_size):
            if greso_prompt_skips[bi]:
                continue
            sl = slice(bi * G, (bi + 1) * G)
            grp_rds = reward_dicts[sl]
            grp_rewards = [rd["total_reward"] for rd in grp_rds]
            grp_task_r = [rd["task_reward"] for rd in grp_rds]
            grp_flags = [bool(rd["is_correct"]) for rd in grp_rds]

            best_correct_txt = None
            best_correct_r = -1e9
            for gi, rd in enumerate(grp_rds):
                if rd["is_correct"] and rd["total_reward"] > best_correct_r:
                    best_correct_r = rd["total_reward"]
                    best_correct_txt = completion_texts[bi * G + gi]

            self.difficulty_cache.update(
                prompt_id=sample_ids[bi],
                rewards=grp_rewards,
                best_correct_text=best_correct_txt,
                is_correct_flags=grp_flags,
            )

            # All-fail group rescue (SSR first, then LUFFY from reference_reasoning).
            # For discrete MCQ/phase tasks, trigger whenever exact accuracy is 0% so DAG partial credit never blocks rescue.
            qt_i = (question_types[bi] or "").strip().lower()
            if qt_i in (_MCQ_QTYPES | _PHASE_QTYPES):
                is_all_fail = not any(grp_flags)
            else:
                is_all_fail = (not any(grp_flags)) and (max(grp_task_r) <= 0.15)
            if is_all_fail and G >= 2 and (self.enable_ssr or self.enable_luffy):
                rescue_text = None
                src_tag = None
                if self.enable_ssr:
                    rescue_text = self.difficulty_cache.get_ssr_trace(sample_ids[bi])
                    if rescue_text:
                        src_tag = "ssr"
                if rescue_text is None and self.enable_luffy:
                    rescue_text = _build_luffy_json_trace(
                        question_types[bi], correct_answers[bi], reference_reasonings[bi]
                    )
                    if rescue_text:
                        src_tag = "luffy"

                if rescue_text:
                    # Replace worst rollout in group (preserves exact B*G peak VRAM!)
                    worst_gi = min(range(G), key=lambda g: grp_rewards[g])
                    row_idx = bi * G + worst_gi
                    tok_ids = tokenizer(
                        rescue_text + (tokenizer.eos_token or ""),
                        add_special_tokens=False,
                        return_tensors="pt",
                    )["input_ids"].squeeze(0).to(device)
                    tok_ids = tok_ids[: self.max_completion_length]
                    new_comp_rows[row_idx] = tok_ids
                    modified_comp_ids = True
                    luffy_row_mask[row_idx] = True

                    rescued_rd = compute_rewards_batch(
                        predictions=[rescue_text],
                        task_types=[question_types[bi]],
                        ground_truths=[correct_answers[bi]],
                        durations_sec=[durations_sec[bi]],
                        invalid_format_penalty=self.invalid_format_penalty,
                        comp_tokens_list=[int(tok_ids.numel())],
                        max_comp_tokens=self.max_completion_length,
                        overlong_buffer_tokens=self.overlong_buffer_tokens,
                        overlong_penalty_max=self.overlong_penalty_max,
                        phase_dag_partial_credit=self.phase_dag_partial_credit,
                    )[0]
                    reward_dicts[row_idx] = rescued_rd
                    completion_texts[row_idx] = rescue_text
                    rescued_count += 1
                    if src_tag == "ssr":
                        ssr_used += 1
                    else:
                        luffy_used += 1

        if modified_comp_ids:
            max_new_len = max(int(t.numel()) for t in new_comp_rows)
            padded_comps = torch.full((batch_size * G, max_new_len), pad_id, dtype=completion_ids.dtype, device=device)
            for idx, row_t in enumerate(new_comp_rows):
                padded_comps[idx, : row_t.numel()] = row_t
            completion_ids = padded_comps
            generated_ids = torch.cat([generated_ids[:, :prompt_len], completion_ids], dim=1)

        rewards_list = [rd["total_reward"] for rd in reward_dicts]
        rewards_tensor = torch.tensor(rewards_list, dtype=torch.float32, device=device)
        rewards_grouped = rewards_tensor.view(batch_size, G)
        group_stds = rewards_grouped.std(dim=-1, keepdim=True, unbiased=G > 1)
        std_mask = group_stds > 1e-6
        zero_std_frac = float((~std_mask.squeeze(-1)).float().mean().item())

        # Diagnostics
        json_valid_frac = sum(1.0 for rd in reward_dicts if rd["json_valid"]) / max(1, len(reward_dicts))
        task_reward_mean = sum(rd["task_reward"] for rd in reward_dicts) / max(1, len(reward_dicts))
        is_correct_frac = sum(1.0 for rd in reward_dicts if rd["is_correct"]) / max(1, len(reward_dicts))
        self._record_metric("reward_mean", float(rewards_tensor.mean().item()))
        self._record_metric("task_reward_mean", task_reward_mean)
        self._record_metric("reward_std", float(group_stds.mean().item()))
        self._record_metric("zero_std_group_fraction", zero_std_frac)
        self._record_metric("json_valid_frac", json_valid_frac)
        self._record_metric("is_correct_frac", is_correct_frac)
        self._record_metric("luffy_rescue_frac", float(luffy_used) / max(1, batch_size))
        self._record_metric("ssr_rescue_frac", float(ssr_used) / max(1, batch_size))
        self._record_metric("noisy_rollout_frac", 1.0 if noisy_applied else 0.0)

        # Build masks (PAD, EOS, optional DAPO truncation mask)
        completion_mask, is_trunc = self._compute_completion_mask(completion_ids, pad_id, eos_id)
        pg_completion_mask = completion_mask
        if self.mask_truncated_completions and is_trunc.any():
            # Never mask LUFFY/SSR teacher rescue rows
            drop_trunc = is_trunc & (~luffy_row_mask)
            pg_completion_mask = completion_mask * (~drop_trunc).float().unsqueeze(-1)
        self._record_metric("truncated_frac", float(is_trunc.float().mean().item()))
        self._record_metric("comp_len_mean", float(completion_mask.sum(dim=-1).float().mean().item()))

        # Compute advantages (zero out any GRESO-skipped prompts)
        advantages_grouped = self._compute_advantages(rewards_grouped, std_mask, sample_ids)
        advantages_grouped = advantages_grouped * active_prompt_mask.unsqueeze(-1).to(advantages_grouped.dtype)
        if luffy_row_mask.any() and self.luffy_neg_adv_scale < 1.0:
            rescued_group_mask = luffy_row_mask.view(batch_size, G).any(dim=-1, keepdim=True)
            neg_rescued_mask = rescued_group_mask & (advantages_grouped < 0.0)
            advantages_grouped = torch.where(
                neg_rescued_mask,
                advantages_grouped * self.luffy_neg_adv_scale,
                advantages_grouped,
            )
        advantages = advantages_grouped.view(-1)

        # ── P1-9 Fix: Skip backward on zero-variance groups when no active signal ──
        has_kl = self.beta > 1e-9
        has_adv_signal = bool((advantages.abs() > 1e-7).any().item())
        if (not has_adv_signal) and (not has_kl) and (rescued_count == 0):
            self._record_metric("zero_std_skipped_frac", 1.0)
            return torch.tensor(0.0, device=device)
        self._record_metric("zero_std_skipped_frac", 0.0)

        # ── Step 4: Prepare Full Forward Inputs ──────────────────────────────
        comp_len = completion_ids.shape[1]
        shift_labels = completion_ids.contiguous()
        full_attention_mask = (generated_ids != pad_id).to(torch.long)
        full_forward_kwargs = dict(expanded_clean_kwargs)
        if prompt_mm_token_type_ids is not None:
            comp_mm = torch.zeros((generated_ids.shape[0], comp_len), dtype=torch.long, device=device)
            full_forward_kwargs["mm_token_type_ids"] = torch.cat(
                [prompt_mm_token_type_ids.repeat_interleave(G, dim=0), comp_mm], dim=1
            )

        # ── Selective T-GRPO Temporal Order Sensitivity Bonus (Zero Re-Rollout) ──
        t_grpo_bonus_val = 0.0
        if has_video and self.t_grpo_bonus > 0.0 and comp_len > 0:
            temp_rows = []
            for bi in range(batch_size):
                if greso_prompt_skips[bi]:
                    continue
                qt_l = (question_types[bi] or "").strip().lower()
                if qt_l not in _TEMPORAL_QTYPES:
                    continue
                sl_start, sl_end = bi * G, (bi + 1) * G
                best_gi = max(range(G), key=lambda g: reward_dicts[sl_start + g]["task_reward"])
                if reward_dicts[sl_start + best_gi]["task_reward"] >= 0.3:
                    temp_rows.append((bi, sl_start + best_gi))

            if temp_rows:
                sel_idx = torch.tensor([r for _, r in temp_rows], device=device, dtype=torch.long)
                v_patch_lens = inputs.get("video_patch_lengths")
                v_grid_lens = inputs.get("video_grid_lengths")
                with torch.no_grad():
                    # Ordered score for selected best rows
                    sel_fw: Dict[str, Any] = {}
                    if "mm_token_type_ids" in full_forward_kwargs:
                        sel_fw["mm_token_type_ids"] = full_forward_kwargs["mm_token_type_ids"][sel_idx]
                    if "pixel_values_videos" in full_forward_kwargs and v_patch_lens and v_grid_lens and len(v_patch_lens) == batch_size:
                        pvv_blocks = []
                        vthw_blocks = []
                        p_starts = [0]
                        g_starts = [0]
                        for n in v_patch_lens:
                            p_starts.append(p_starts[-1] + int(n))
                        for n in v_grid_lens:
                            g_starts.append(g_starts[-1] + int(n))
                        for bi, _ in temp_rows:
                            pvv_blocks.append(forward_kwargs["pixel_values_videos"][p_starts[bi] : p_starts[bi + 1]])
                            vthw_blocks.append(forward_kwargs["video_grid_thw"][g_starts[bi] : g_starts[bi + 1]])
                        sel_pvv = torch.cat(pvv_blocks, dim=0)
                        sel_vthw = torch.cat(vthw_blocks, dim=0)
                        sel_shuf_pvv = shuffle_video_temporal_order(sel_pvv, sel_vthw)

                        ord_fw = dict(sel_fw, pixel_values_videos=sel_pvv, video_grid_thw=sel_vthw)
                        shuf_fw = dict(sel_fw, pixel_values_videos=sel_shuf_pvv, video_grid_thw=sel_vthw)
                        lp_ord = self._forward_per_token_logps(
                            unwrapped_model, generated_ids[sel_idx], full_attention_mask[sel_idx],
                            shift_labels[sel_idx], completion_mask[sel_idx], comp_len, ord_fw, autocast_ctx,
                        )
                        lp_shuf = self._forward_per_token_logps(
                            unwrapped_model, generated_ids[sel_idx], full_attention_mask[sel_idx],
                            shift_labels[sel_idx], completion_mask[sel_idx], comp_len, shuf_fw, autocast_ctx,
                        )
                        denom_s = completion_mask[sel_idx].sum(dim=-1).clamp_min(1.0)
                        gap = (lp_ord.sum(dim=-1) - lp_shuf.sum(dim=-1)) / denom_s
                        for k_i, (_, row_idx) in enumerate(temp_rows):
                            g_val = float(gap[k_i].item())
                            if g_val > 0.0:
                                bonus = self.t_grpo_bonus * (1.0 / (1.0 + math.exp(-g_val / max(self.t_grpo_mu, 1e-3))))
                                advantages[row_idx] = advantages[row_idx] + bonus
                                t_grpo_bonus_val += bonus
                        t_grpo_bonus_val /= len(temp_rows)
        self._record_metric("t_grpo_bonus", t_grpo_bonus_val)

        # ── Reference Policy Forward (only if beta > 0; unwrapped for DDP safety) ──
        ref_per_token_logps = None
        if has_kl:
            with torch.no_grad(), self._frozen_reference_context(unwrapped_model):
                ref_per_token_logps = self._forward_per_token_logps(
                    unwrapped_model, generated_ids, full_attention_mask, shift_labels,
                    completion_mask, comp_len, full_forward_kwargs, autocast_ctx,
                )

        # ── Old Policy Forward (P1-8: skip when 1 PPO epoch & lora_dropout==0) ──
        lora_dropout = float(getattr(self.args, "lora_dropout", 0.0) or 0.0)
        need_separate_old = (self.num_ppo_epochs > 1) or (lora_dropout > 0.0)
        cached_old_logps = None
        if need_separate_old:
            with torch.no_grad():
                cached_old_logps = self._forward_per_token_logps(
                    unwrapped_model, generated_ids, full_attention_mask, shift_labels,
                    completion_mask, comp_len, full_forward_kwargs, autocast_ctx,
                )

        # ── PAPO Masked-Video Logprobs (no_grad baseline on best positive-advantage row) ──
        papo_sel_idx = None
        papo_logp_mask = None
        if has_video and self.papo_weight > 0.0 and comp_len > 0:
            pos_rows = [
                r for r in range(batch_size * G)
                if (advantages[r].item() > 0.0)
                and (not luffy_row_mask[r].item())
                and (not greso_prompt_skips[r // G])
            ]
            if pos_rows:
                best_r = max(pos_rows, key=lambda r: rewards_list[r])
                bi_p = best_r // G
                v_patch_lens = inputs.get("video_patch_lengths")
                v_grid_lens = inputs.get("video_grid_lengths")
                if v_patch_lens and v_grid_lens and len(v_patch_lens) == batch_size:
                    p_start = sum(int(x) for x in v_patch_lens[:bi_p])
                    p_end = p_start + int(v_patch_lens[bi_p])
                    g_start = sum(int(x) for x in v_grid_lens[:bi_p])
                    g_end = g_start + int(v_grid_lens[bi_p])
                    v_blk = forward_kwargs["pixel_values_videos"][p_start:p_end]
                    g_blk = forward_kwargs["video_grid_thw"][g_start:g_end]
                    v_masked = mask_video_patches_for_papo(v_blk, g_blk, mask_ratio=self.papo_mask_ratio)
                    papo_fw: Dict[str, Any] = {
                        "pixel_values_videos": v_masked,
                        "video_grid_thw": g_blk,
                    }
                    if "mm_token_type_ids" in full_forward_kwargs:
                        papo_fw["mm_token_type_ids"] = full_forward_kwargs["mm_token_type_ids"][best_r : best_r + 1]
                    papo_sel_idx = best_r
                    with torch.no_grad():
                        papo_logp_mask = self._forward_per_token_logps(
                            unwrapped_model,
                            generated_ids[best_r : best_r + 1],
                            full_attention_mask[best_r : best_r + 1],
                            shift_labels[best_r : best_r + 1],
                            completion_mask[best_r : best_r + 1],
                            comp_len,
                            papo_fw,
                            autocast_ctx,
                        )

        # ── Step 5: Current Policy Forward & RLVR Loss (1 or K PPO Epochs) ───
        model.train()
        total_loss_accum = None
        for ppo_ep in range(self.num_ppo_epochs):
            per_token_logps = self._forward_per_token_logps(
                model, generated_ids, full_attention_mask, shift_labels,
                completion_mask, comp_len, full_forward_kwargs, autocast_ctx,
            )
            old_lp = cached_old_logps if cached_old_logps is not None else per_token_logps.detach()

            policy_loss, rl_stats = self._compute_rlvr_token_loss(
                per_token_logps=per_token_logps,
                old_per_token_logps=old_lp,
                advantages=advantages,
                completion_mask=pg_completion_mask,
                luffy_row_mask=luffy_row_mask,
                row_weights=greso_row_weights if self.enable_greso else None,
            )

            loss_step = policy_loss

            # Optional KL penalty (only when beta > 0; exclude GRESO-skipped rows)
            approx_kl_val = 0.0
            if ref_per_token_logps is not None:
                kl_mask = completion_mask
                if self.enable_greso and any(greso_prompt_skips):
                    active_rows = (greso_row_weights > 0.0).to(kl_mask.dtype).unsqueeze(-1)
                    kl_mask = kl_mask * active_rows
                log_ratio_ref = torch.clamp(ref_per_token_logps - per_token_logps, min=-20.0, max=20.0)
                per_token_kl = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0) * kl_mask
                denom_kl = kl_mask.sum().clamp_min(1.0)
                approx_kl = per_token_kl.sum() / denom_kl
                approx_kl_val = float(approx_kl.detach().item())
                loss_step = loss_step + self.beta * approx_kl

            # Optional PAPO perception contrast on best positive-advantage completion.
            # Default "margin" mode is strictly one-sided (only pushes lp_clean UP toward lp_mask + 1.0).
            papo_kl_val = 0.0
            if papo_sel_idx is not None and papo_logp_mask is not None:
                lp_clean_sel = per_token_logps[papo_sel_idx : papo_sel_idx + 1]
                m_sel = completion_mask[papo_sel_idx : papo_sel_idx + 1]
                if self.papo_loss_mode == "k3_legacy":
                    delta_papo = torch.clamp(papo_logp_mask - lp_clean_sel, min=-10.0, max=10.0)
                    k3_papo = (torch.exp(delta_papo) - delta_papo - 1.0).clamp(max=2.0) * m_sel
                    papo_kl = k3_papo.sum() / m_sel.sum().clamp_min(1.0)
                    papo_kl_val = float(papo_kl.detach().item())
                    loss_step = loss_step - self.papo_weight * papo_kl
                else:
                    margin_gap = lp_clean_sel - papo_logp_mask  # positive when clean video beats masked video
                    papo_hinge = F.relu(1.0 - margin_gap).clamp(max=2.0) * m_sel
                    papo_loss = papo_hinge.sum() / m_sel.sum().clamp_min(1.0)
                    papo_kl_val = float(papo_loss.detach().item())
                    loss_step = loss_step + self.papo_weight * papo_loss

            if self.num_ppo_epochs > 1:
                loss_step = loss_step / float(self.num_ppo_epochs)

            if ppo_ep == self.num_ppo_epochs - 1:
                total_loss_accum = loss_step
            else:
                self.accelerator.backward(loss_step / max(self._current_scale_div, 1.0))

            with torch.no_grad():
                valid_lp = per_token_logps[completion_mask.bool()] if completion_mask.sum() > 0 else per_token_logps.view(-1)
                ent_proxy = float((-valid_lp.mean()).item()) if valid_lp.numel() > 0 else 0.0

            self._record_metric("grpo_loss", float(policy_loss.detach().item()))
            self._record_metric("total_loss", float(loss_step.detach().item()))
            self._record_metric("approx_kl", approx_kl_val)
            self._record_metric("beta_kl", self.beta * approx_kl_val)
            self._record_metric("papo_kl", papo_kl_val)
            self._record_metric("entropy_proxy", ent_proxy)
            for k, v in rl_stats.items():
                self._record_metric(k, v)

        if return_outputs:
            return total_loss_accum, None
        return total_loss_accum

    # ── Mid-Training Validation with Per-Task Metrics (P1-13 fix) ────────────

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        device = self.args.device
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor

        prompt_input_ids = inputs["prompt_input_ids"].to(device)
        prompt_attention_mask = inputs["prompt_attention_mask"].to(device)
        prompt_mm_token_type_ids = inputs.get("prompt_mm_token_type_ids")
        if prompt_mm_token_type_ids is not None:
            prompt_mm_token_type_ids = prompt_mm_token_type_ids.to(device)

        forward_kwargs: Dict[str, Any] = {}
        if "pixel_values_videos" in inputs:
            forward_kwargs["pixel_values_videos"] = inputs["pixel_values_videos"].to(device)
            forward_kwargs["video_grid_thw"] = inputs["video_grid_thw"].to(device)
        elif "pixel_values" in inputs:
            forward_kwargs["pixel_values"] = inputs["pixel_values"].to(device)
            forward_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)
        if "second_per_grid_ts" in inputs:
            forward_kwargs["second_per_grid_ts"] = inputs["second_per_grid_ts"]

        compute_dtype = (
            torch.bfloat16 if getattr(self.args, "bf16", False)
            else (torch.float16 if getattr(self.args, "fp16", False) else torch.float32)
        )
        use_autocast = getattr(self.args, "bf16", False) or getattr(self.args, "fp16", False)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=compute_dtype)
            if use_autocast and torch.cuda.is_available()
            else nullcontext()
        )

        model.eval()
        gen_kwargs = {
            "input_ids": prompt_input_ids,
            "attention_mask": prompt_attention_mask,
            "max_new_tokens": self.max_completion_length,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if prompt_mm_token_type_ids is not None:
            gen_kwargs["mm_token_type_ids"] = prompt_mm_token_type_ids
        gen_kwargs.update(forward_kwargs)

        unwrapped_model = self.accelerator.unwrap_model(model)
        prev_use_cache = getattr(unwrapped_model.config, "use_cache", False)
        unwrapped_model.config.use_cache = True
        try:
            with torch.no_grad(), autocast_ctx:
                generated_ids = unwrapped_model.generate(**gen_kwargs)
        finally:
            unwrapped_model.config.use_cache = prev_use_cache

        if getattr(self.args, "bits", 16) in (4, 8) and torch.cuda.is_available():
            torch.cuda.empty_cache()

        prompt_len = prompt_input_ids.shape[1]
        completion_ids = generated_ids[:, prompt_len:]
        completion_texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        correct_answers = list(inputs["correct_answers"])
        question_types = list(inputs["question_types"])
        durations_sec = list(inputs.get("durations_sec", [None] * len(completion_texts)))

        rds = compute_rewards_batch(
            predictions=completion_texts,
            task_types=question_types,
            ground_truths=correct_answers,
            durations_sec=durations_sec,
            invalid_format_penalty=self.invalid_format_penalty,
            phase_dag_partial_credit=self.phase_dag_partial_credit,
        )
        for qt, gt, rd, c_ids in zip(question_types, correct_answers, rds, completion_ids):
            rec: Dict[str, Any] = {
                "question_type": qt,
                "total_reward": rd["total_reward"],
                "task_reward": rd["task_reward"],
                "is_correct": float(rd["is_correct"]),
                "json_valid": float(rd["json_valid"]),
                "comp_len": int((c_ids != tokenizer.pad_token_id).sum().item()),
            }
            if qt == "boundary_detection":
                pred_t = _extract_predicted_timestamp(rd.get("parsed"))
                if pred_t is not None and isinstance(gt, dict) and "timestamp" in gt:
                    rec["boundary_err"] = abs(pred_t - float(gt["timestamp"]))
            self._eval_records_buf.append(rec)

        avg_reward = sum(r["total_reward"] for r in rds) / max(len(rds), 1)
        loss = torch.tensor(1.0 - avg_reward, dtype=torch.float32, device=device)
        return (loss, None, None)

    def _build_stratified_eval_subset(self, dataset, max_samples: int):
        """Deterministic stratified subset capping mid-training eval runtime."""
        n = len(dataset)
        if max_samples <= 0 or n <= max_samples:
            return dataset
        raw_list = getattr(dataset, "list_data_dict", None)
        if not raw_list:
            idxs = list(range(0, n, max(1, n // max_samples)))[:max_samples]
            return Subset(dataset, idxs)

        by_qt: Dict[str, List[int]] = defaultdict(list)
        for i, item in enumerate(raw_list):
            by_qt[str(item.get("question_type", "unknown"))].append(i)

        selected: List[int] = []
        rng = random.Random(42)
        for qt in sorted(by_qt):
            pool = list(by_qt[qt])
            rng.shuffle(pool)
            alloc = max(1, int(round(max_samples * (len(pool) / float(n)))))
            selected.extend(pool[:alloc])
        selected = sorted(selected)[:max_samples]
        return Subset(dataset, selected)

    def evaluation_loop(
        self,
        dataloader: DataLoader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> EvalLoopOutput:
        self._eval_records_buf = []
        eval_dl = dataloader
        if self.eval_max_samples > 0 and hasattr(dataloader, "dataset") and len(dataloader.dataset) > self.eval_max_samples:
            sub_ds = self._build_stratified_eval_subset(dataloader.dataset, self.eval_max_samples)
            eval_dl = DataLoader(
                sub_ds,
                batch_size=self.args.eval_batch_size,
                collate_fn=dataloader.collate_fn,
                num_workers=0,
                pin_memory=False,
            )
            logger.info("Mid-training eval capped to %d/%d stratified samples.", len(sub_ds), len(dataloader.dataset))

        out = super().evaluation_loop(
            eval_dl,
            description=description,
            prediction_loss_only=True,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        recs = self._eval_records_buf
        if getattr(self.args, "world_size", 1) > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                gathered = [None] * dist.get_world_size()
                dist.all_gather_object(gathered, recs)
                recs = [item for part in gathered if part for item in part]

        if recs:
            n = len(recs)
            metrics = dict(out.metrics)
            metrics[f"{metric_key_prefix}_reward_mean"] = sum(r["total_reward"] for r in recs) / n
            metrics[f"{metric_key_prefix}_task_reward_mean"] = sum(r["task_reward"] for r in recs) / n
            metrics[f"{metric_key_prefix}_json_parse_rate"] = sum(r["json_valid"] for r in recs) / n
            metrics[f"{metric_key_prefix}_exact_acc"] = sum(r["is_correct"] for r in recs) / n
            metrics[f"{metric_key_prefix}_comp_len_mean"] = sum(r["comp_len"] for r in recs) / n

            by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in recs:
                by_qt[r["question_type"]].append(r)

            mcq_recs = [r for qt, rs in by_qt.items() if qt in _MCQ_QTYPES for r in rs]
            if mcq_recs:
                metrics[f"{metric_key_prefix}_mcq_acc"] = sum(r["is_correct"] for r in mcq_recs) / len(mcq_recs)

            ph_recs = [r for qt, rs in by_qt.items() if qt in _PHASE_QTYPES for r in rs]
            if ph_recs:
                metrics[f"{metric_key_prefix}_phase_exact_acc"] = sum(r["is_correct"] for r in ph_recs) / len(ph_recs)
                metrics[f"{metric_key_prefix}_phase_dag_score"] = sum(r["task_reward"] for r in ph_recs) / len(ph_recs)

            tl_recs = by_qt.get("temporal_localization", [])
            if tl_recs:
                metrics[f"{metric_key_prefix}_tiou_mean"] = sum(r["task_reward"] for r in tl_recs) / len(tl_recs)

            bd_recs = by_qt.get("boundary_detection", [])
            if bd_recs:
                metrics[f"{metric_key_prefix}_boundary_exp_reward"] = sum(r["task_reward"] for r in bd_recs) / len(bd_recs)
                errs = sorted(r["boundary_err"] for r in bd_recs if "boundary_err" in r)
                if errs:
                    metrics[f"{metric_key_prefix}_boundary_mae_sec"] = sum(errs) / len(errs)
                    metrics[f"{metric_key_prefix}_boundary_median_err_sec"] = errs[len(errs) // 2]

            out = EvalLoopOutput(
                predictions=out.predictions,
                label_ids=out.label_ids,
                metrics=metrics,
                num_samples=n,
            )
        self._eval_records_buf = []
        return out
