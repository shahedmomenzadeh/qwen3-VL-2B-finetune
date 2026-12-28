import dataclasses
from dataclasses import dataclass, field
from typing import Optional

try:
    from accelerate.utils import ParallelismConfig as _PC
except Exception:
    class _PC:
        pass

import transformers.training_args as _ta
if not hasattr(_ta, "ParallelismConfig"):
    _ta.ParallelismConfig = _PC

from transformers import TrainingArguments as HFTrainingArguments

# Optional TRL import (unused by QwenGRPOTrainer; guarded so lightweight envs without trl still import).
try:
    from trl import GRPOConfig as GRPOConfigTRL  # noqa: F401
except Exception:
    GRPOConfigTRL = None

_HF_TA_HAS_WARMUP_RATIO = any(
    f.name == "warmup_ratio" for f in dataclasses.fields(HFTrainingArguments)
)


@dataclass
class ModelArguments:
    model_id: Optional[str] = field(default="Qwen/Qwen3-VL-2B-Instruct")


@dataclass
class TrainingArguments(HFTrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    # Compatibility shim: transformers 5.x removed warmup_ratio and accepts float ratios in warmup_steps.
    warmup_ratio: Optional[float] = field(
        default=0.0 if _HF_TA_HAS_WARMUP_RATIO else None,
        metadata={"help": "Warmup ratio in [0, 1). Mapped to warmup_steps automatically on transformers>=5."},
    )

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0

    max_seq_length: int = field(
        default=32768,
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )

    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use (16 = native bf16/fp16, 8/4 = QLoRA)."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: Optional[str] = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    use_liger_kernel: bool = True

    # Generation-based evaluation settings
    generation_max_new_tokens: int = field(
        default=512,
        metadata={"help": "Maximum number of new tokens to generate during evaluation."}
    )

    # Disconnect-resilient HF Hub sync & auto-resume settings
    hf_sync_enable: bool = field(default=False, metadata={"help": "Enable async checkpoint/log sync to HF Hub."})
    hf_hub_repo: str = field(default="", metadata={"help": "Target HF model repo for merged model uploads."})
    hf_runs_repo: str = field(default="", metadata={"help": "Target HF dataset repo for checkpoints & logs."})
    hf_hub_private: bool = field(default=False, metadata={"help": "Create HF repos as private."})
    hf_stage_name: str = field(default="sft_v2", metadata={"help": "Stage folder prefix inside hf_runs_repo."})
    hf_sync_every_n_saves: int = field(default=1, metadata={"help": "Upload every Nth local checkpoint save."})
    hf_sync_logs_interval_steps: int = field(default=20, metadata={"help": "Sync logs to HF Hub every N optimizer steps."})
    hf_keep_remote_checkpoints: int = field(default=3, metadata={"help": "Max remote checkpoints retained per stage."})
    auto_resume_from_hub: bool = field(default=False, metadata={"help": "Download & resume latest checkpoint from HF Hub."})
    run_log_dir: str = field(default="", metadata={"help": "Directory for structured metrics.jsonl and config.json logs."})

    def __post_init__(self):
        if not _HF_TA_HAS_WARMUP_RATIO and self.warmup_ratio is not None:
            wr = float(self.warmup_ratio)
            if wr > 0.0 and (self.warmup_steps is None or float(self.warmup_steps) == 0.0):
                self.warmup_steps = wr
        super().__post_init__()


@dataclass
class GRPOArguments(TrainingArguments):
    lora_dropout: float = 0.0  # 0.0 for deterministic old/current logprobs in GRPO
    hf_stage_name: str = field(default="grpo_v2", metadata={"help": "Stage folder prefix inside hf_runs_repo."})

    # Core RLVR settings
    num_generations: int = field(
        default=6,
        metadata={"help": "Number of generations per prompt to sample for relative policy optimization."}
    )
    beta: float = field(
        default=0.04,
        metadata={
            "help": "KL coefficient anchoring policy to SFT reference (default 0.04; cheap & exact in LoRA mode)."
        },
    )
    rl_loss_type: str = field(
        default="sapo",
        metadata={"help": "Policy optimization loss: sapo | dapo | gspo | cispo | grpo."}
    )
    sapo_tau_pos: float = field(default=1.0, metadata={"help": "SAPO sigmoid gate sharpness for positive advantages."})
    sapo_tau_neg: float = field(default=1.05, metadata={"help": "SAPO sigmoid gate sharpness for negative advantages."})
    epsilon_low: float = field(default=0.2, metadata={"help": "Lower PPO/DAPO clip epsilon."})
    epsilon_high: float = field(default=0.28, metadata={"help": "Upper Clip-Higher DAPO clip epsilon."})
    advantage_scale: str = field(
        default="none",
        metadata={"help": "Advantage scaling mode: none (Dr. GRPO r-mean) | batch | group."}
    )
    num_ppo_epochs: int = field(default=1, metadata={"help": "PPO update epochs per rollout batch."})
    mask_truncated_completions: bool = field(
        default=True,
        metadata={"help": "Mask completions hitting max_completion_length without EOS from PG loss (DAPO)."}
    )
    overlong_buffer_tokens: int = field(
        default=100,
        metadata={"help": "DAPO soft overlong shaping buffer length before max_completion_length."}
    )
    overlong_penalty_max: float = field(
        default=0.5,
        metadata={"help": "Maximum negative penalty applied by soft overlong shaping."}
    )
    clip_cov_ratio: float = field(
        default=0.0,
        metadata={"help": "If >0, detach gradients on top fraction of high-Cov(logp, A) tokens (Clip-Cov)."}
    )
    invalid_format_penalty: float = field(
        default=-0.2,
        metadata={"help": "Explicit negative reward for invalid JSON / schema / short reasoning (P0-5 fix)."}
    )
    phase_dag_partial_credit: float = field(
        default=0.0,
        metadata={"help": "Optional partial credit for DAG-adjacent phase predictions (default 0.0 to prevent P02 hub hacking)."}
    )

    # Zero-variance elimination & multimodal grounding
    enable_greso: bool = field(default=True, metadata={"help": "Enable GRESO pre-rollout difficulty caching."})
    greso_easy_replay_prob: float = field(default=0.10, metadata={"help": "Anchor replay probability for saturated prompts."})
    greso_ema_alpha: float = field(default=0.3, metadata={"help": "EMA smoothing factor for DifficultyCache pass rate."})
    greso_min_obs_before_skip: int = field(
        default=1,
        metadata={"help": "Minimum observations per prompt before GRESO skips saturated prompts (1 activates skipping on epoch 2)."}
    )
    enable_luffy: bool = field(default=True, metadata={"help": "Enable LUFFY off-policy reference trace rescue on all-fail groups."})
    luffy_gamma: float = field(
        default=0.1,
        metadata={"help": "LUFFY stop-grad denominator smoothing gamma: dL/d(log p) = -(p/(p+gamma))*A."}
    )
    luffy_neg_adv_scale: float = field(
        default=0.25,
        metadata={"help": "Scale factor on negative advantages of failed rollouts inside LUFFY/SSR-rescued all-fail groups to prevent net-negative syntax/language drift."}
    )
    enable_ssr: bool = field(default=True, metadata={"help": "Enable SSR verified-trace replay cache on all-fail groups."})
    noisy_rollout_prob: float = field(
        default=0.35,
        metadata={"help": "Probability of applying annealed visual perturbation to half of rollout group (NoisyRollout)."}
    )
    papo_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for PAPO perception contrast (disabled by default; try 0.005-0.01 with papo_loss_mode=margin)."}
    )
    papo_loss_mode: str = field(
        default="margin",
        metadata={"help": "PAPO perception loss formulation: margin (one-sided hinge pushing lp_clean >= lp_mask + 1) | k3_legacy."}
    )
    papo_mask_ratio: float = field(
        default=0.6,
        metadata={"help": "Fraction of video patch tokens masked during PAPO implicit perception contrast."}
    )
    t_grpo_bonus: float = field(
        default=0.25,
        metadata={"help": "Selective T-GRPO temporal order sensitivity bonus on temporal tasks."}
    )
    t_grpo_mu: float = field(
        default=0.8,
        metadata={"help": "Threshold/scale parameter controlling T-GRPO temporal bonus gating."}
    )
    use_vllm: bool = field(
        default=False,
        metadata={"help": "Optional vLLM rollout engine (falls back to KV-cached HF generate if vLLM unavailable)."}
    )

    # Sampling
    temperature: float = 1.05
    top_p: float = 0.95
    top_k: int = 50
    min_p: Optional[float] = None
    repetition_penalty: float = 1.0
    max_completion_length: int = 512
    max_prompt_length: int = 4096
    grpo_micro_prompts: int = field(
        default=1,
        metadata={"help": "Prompts per compute_loss call in training_step micro-batching (1 = one prompt at a time)."},
    )
    eval_max_samples: int = field(
        default=0,
        metadata={"help": "If >0, cap mid-training validation to this many stratified samples."}
    )
    # Legacy flags kept for backward compatibility with v1 scripts.
    use_liger_loss: bool = field(default=False, metadata={"help": "Legacy: no-op for QwenGRPOTrainer (manual RLVR loss)."})
    liger_grpo_loss_type: Optional[str] = field(
        default=None,
        metadata={"help": "Legacy alias; mapped to rl_loss_type only if rl_loss_type is unset."},
    )


@dataclass
class DataArguments:
    data_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    eval_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the evaluation data."}
    )
    eval_image_folder: Optional[str] = field(
        default=None, metadata={"help": "Path to the evaluation image data."}
    )
    lazy_preprocess: bool = False
    image_folder: Optional[str] = field(default=None)
    secondary_video_folder: Optional[str] = field(
        default=None,
        metadata={"help": "Fallback video root (e.g. dataset_grpo) for cold-start temporal SFT samples."}
    )
    image_min_pixels: Optional[int] = field(default=3136)
    image_max_pixels: Optional[int] = field(default=12845056)
    video_min_pixels: Optional[int] = field(default=102400)   # 100 * 32 * 32
    video_max_pixels: Optional[int] = field(default=262144)   # 256 * 32 * 32
    image_resized_width: Optional[int] = field(default=None)
    image_resized_height: Optional[int] = field(default=None)
    video_resized_width: Optional[int] = field(default=None)
    video_resized_height: Optional[int] = field(default=None)
    fps: Optional[float] = field(default=None, metadata={"help": "Frames per second for video data."})
    nframes: Optional[int] = field(default=None, metadata={"help": "Target number of frames for clip video data."})
    full_video_nframes: Optional[int] = field(
        default=128,
        metadata={"help": "Target number of frames for long full_video narration samples."}
    )
    min_phase_nframes: Optional[int] = field(
        default=50,
        metadata={"help": "Minimum frame budget preserved for phase-task clips (prevents dropping 50-frame clips)."}
    )
    enforce_qwen3_pixel_align: bool = field(
        default=True,
        metadata={"help": "Snap video_min_pixels / video_max_pixels to multiples of 32*32 (Qwen3-VL patch=16, merge=2)."}
    )
    task_adaptive_fps: bool = field(
        default=True,
        metadata={"help": "Adjust effective frame budget per task (full_video vs phase vs clip) automatically."}
    )
    video_meta_cache_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to video_meta_cache.json built by prepare_optimized_datasets.py (avoids double decord open)."}
    )
    enable_reasoning: bool = field(
        default=False,
        metadata={"help": "Enable reasoning-field parsing and model-specific <think> prompt formatting when supported."},
    )
