import ast
import importlib.util
import os
import pathlib
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    HfArgumentParser,
)

# Env quirk: deepspeed may be importable without CUDA_HOME for its JIT op check;
# only hide it if DS_ALLOW_IMPORT != 1.
if os.environ.get("DS_ALLOW_IMPORT", "0") != "1":
    try:
        import accelerate.utils.other as _acc_other

        _acc_other.is_deepspeed_available = lambda *a, **k: False
        try:
            import transformers.utils.import_utils as _tui

            _tui.is_deepspeed_available = lambda *a, **k: False
        except Exception:
            pass
    except Exception:
        pass

from model.load_model import get_qwen_vl_generation_backbone, load_qwen_vl_generation_model
from trainer.grpo_trainer import QwenGRPOTrainer
from dataset.grpo_dataset import make_grpo_data_module
from params import DataArguments, ModelArguments, GRPOArguments
from hf_sync import HFCheckpointAndLogCallback, maybe_resume_from_hub
from train.train_utils import (
    get_peft_state_dict,
    get_peft_state_non_lora,
    safe_save_model_for_hf_trainer,
)

local_rank = None


def rank0_print(*args):
    if local_rank == 0 or local_rank == "0" or local_rank is None:
        print(*args)


def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=None, verbose=True):
    lora_namespan_exclude = list(lora_namespan_exclude or [])
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        rank0_print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names


def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        if p.dtype.is_floating_point or p.dtype.is_complex:
            p.requires_grad = requires_grad


def configure_vision_tower(model, training_args, compute_dtype, device):
    backbone = get_qwen_vl_generation_backbone(model)
    vision_tower = backbone.visual
    # Calling .to() on 4-bit/8-bit bitsandbytes quantized modules raises ValueError;
    # device_map={"": training_args.device} already placed them on this rank's GPU.
    if getattr(training_args, "bits", 16) not in (4, 8):
        vision_tower.to(dtype=compute_dtype, device=device)

    set_requires_grad(backbone.visual.parameters(), not training_args.freeze_vision_tower)
    set_requires_grad(backbone.visual.merger.parameters(), not training_args.freeze_merger)
    if hasattr(backbone.visual, "deepstack_merger_list"):
        set_requires_grad(backbone.visual.deepstack_merger_list.parameters(), not training_args.freeze_merger)


def configure_llm(model, training_args):
    backbone = get_qwen_vl_generation_backbone(model)
    set_requires_grad(model.lm_head.parameters(), not training_args.freeze_llm)
    set_requires_grad(backbone.language_model.parameters(), not training_args.freeze_llm)


def unfreeze_topk_layers(model, k_llm: int = 0, k_vis: int = 0):
    backbone = get_qwen_vl_generation_backbone(model)
    if k_llm and hasattr(backbone, "language_model") and hasattr(backbone.language_model, "layers"):
        for layer in backbone.language_model.layers[-k_llm:]:
            for p in layer.parameters():
                if p.dtype.is_floating_point or p.dtype.is_complex:
                    p.requires_grad = True

    if k_vis and hasattr(backbone, "visual") and hasattr(backbone.visual, "blocks"):
        for blk in backbone.visual.blocks[-k_vis:]:
            for p in blk.parameters():
                if p.dtype.is_floating_point or p.dtype.is_complex:
                    p.requires_grad = True


def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, GRPOArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if data_args.nframes is not None and data_args.fps is not None:
        raise ValueError("You cannot set both `nframes` and `fps` at the same time. Please set only one of them.")

    if training_args.lora_enable and not training_args.freeze_llm:
        raise ValueError("If `lora_enable` is True, `freeze_llm` must also be True.")

    if not training_args.lora_enable:
        assert not training_args.vision_lora, (
            "Error: training_args.lora_enable is not enabled, but training_args.vision_lora is enabled."
        )

    if training_args.vision_lora and not training_args.freeze_vision_tower:
        raise ValueError("If `vision_lora` is True, `freeze_vision_tower` must also be True.")
    else:
        if training_args.lora_namespan_exclude is not None:
            if isinstance(training_args.lora_namespan_exclude, str):
                training_args.lora_namespan_exclude = ast.literal_eval(training_args.lora_namespan_exclude)
        else:
            training_args.lora_namespan_exclude = []

        if not training_args.vision_lora:
            training_args.lora_namespan_exclude += ["visual"]

    # Gracefully fallback to SDPA if flash_attn isn't installed
    if not training_args.disable_flash_attn2 and importlib.util.find_spec("flash_attn") is None:
        rank0_print("WARNING: flash_attn not installed — falling back to SDPA.")
        training_args.disable_flash_attn2 = True

    local_rank = training_args.local_rank

    # Auto-guard bf16 and tf32 on Turing / pre-Ampere GPUs (e.g. Kaggle Tesla T4 sm_75)
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        if training_args.bf16:
            rank0_print("WARNING: GPU does not support bf16 (e.g., Tesla T4) — switching to fp16.")
            training_args.bf16 = False
            training_args.fp16 = True
        if getattr(training_args, "tf32", False):
            training_args.tf32 = False

    # DDP + LoRA optimization: avoid unused-parameter overhead when every trainable param participates
    if training_args.world_size > 1 and training_args.lora_enable:
        if getattr(training_args, "ddp_find_unused_parameters", None) is None:
            training_args.ddp_find_unused_parameters = False

    compute_dtype = (
        torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        bnb_model_from_pretrained_args.update(
            dict(
                device_map={"": training_args.device},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=training_args.bits == 4,
                    load_in_8bit=training_args.bits == 8,
                    llm_int8_skip_modules=["visual", "lm_head"],
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=training_args.double_quant,
                    bnb_4bit_quant_type=training_args.quant_type,
                ),
            )
        )

    model = load_qwen_vl_generation_model(
        model_args.model_id,
        dtype=compute_dtype,
        attn_implementation="sdpa" if training_args.disable_flash_attn2 else "flash_attention_2",
        **bnb_model_from_pretrained_args,
    )

    model.config.use_cache = False
    configure_llm(model, training_args)
    configure_vision_tower(model, training_args, compute_dtype, training_args.device)

    if training_args.gradient_checkpointing:
        # Multi-GPU DDP + LoRA requires use_reentrant=False to avoid autograd graph crashes
        if training_args.vision_lora or training_args.world_size > 1:
            training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        else:
            training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}
        model.enable_input_require_grads()

    if training_args.bits in [4, 8]:
        model.config.dtype = (
            torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)
        )
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training_args.gradient_checkpointing,
            gradient_checkpointing_kwargs=training_args.gradient_checkpointing_kwargs,
        )

    if training_args.lora_enable:
        lora_namespan_exclude = training_args.lora_namespan_exclude
        peft_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_target_linear_names(
                model,
                lora_namespan_exclude=lora_namespan_exclude,
                num_lora_modules=training_args.num_lora_modules,
            ),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            use_dora=training_args.use_dora,  # P2 fix
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA to the model for GRPO/RLVR...")
        model = get_peft_model(model, peft_config)

        if not training_args.freeze_vision_tower:
            for name, param in model.named_parameters():
                if "visual" in name and (param.dtype.is_floating_point or param.dtype.is_complex):
                    param.requires_grad = True

        if not training_args.freeze_merger:
            for name, param in model.named_parameters():
                if "merger" in name and (param.dtype.is_floating_point or param.dtype.is_complex):
                    param.requires_grad = True

    # P2 fix: apply unfreeze_topk_layers AFTER get_peft_model
    unfreeze_topk_layers(
        model,
        k_llm=getattr(training_args, "unfreeze_topk_llm", 0),
        k_vis=getattr(training_args, "unfreeze_topk_vision", 0),
    )

    processor = AutoProcessor.from_pretrained(model_args.model_id)

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer

        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if "norm" in name:
                module = module.to(torch.float32)
            if "lm_head" in name or "embed_token" in name:
                if hasattr(module, "weight"):
                    module = module.to(torch.float32)

    # PyTorch GradScaler (used with fp16=True) cannot unscale FP16 gradients:
    # keep all trainable parameters in float32 master precision for fp16 QLoRA.
    if training_args.fp16:
        cast_count = 0
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32 and p.dtype.is_floating_point:
                p.data = p.data.to(torch.float32)
                cast_count += 1
        if cast_count:
            rank0_print(f"Cast {cast_count} trainable parameter tensors to float32 for fp16 GradScaler stability.")

    data_module = make_grpo_data_module(
        model_id=model_args.model_id,
        processor=processor,
        data_args=data_args,
    )

    dc_path = os.path.join(training_args.output_dir, "difficulty_cache.json")

    # Resolve resume checkpoint BEFORE creating trainer so restored difficulty_cache.json loads cleanly.
    # In DDP, only rank 0 hits HF Hub; broadcast the resolved local path after barrier.
    resume_ckpt = None
    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    is_main = getattr(training_args, "process_index", 0) == 0
    if training_args.auto_resume_from_hub and training_args.hf_runs_repo:
        if is_main:
            resume_ckpt = maybe_resume_from_hub(
                runs_repo=training_args.hf_runs_repo,
                stage_name=training_args.hf_stage_name,
                local_checkpoints_dir=training_args.output_dir,
                token=os.environ.get("HF_TOKEN"),
                difficulty_cache_path=dc_path,
                run_log_dir=training_args.run_log_dir or os.path.join(training_args.output_dir, "logs"),
            )
        if is_dist:
            obj = [resume_ckpt]
            torch.distributed.broadcast_object_list(obj, src=0)
            resume_ckpt = obj[0]
            torch.distributed.barrier()
    elif list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        resume_ckpt = True

    trainer_holder = {}

    hf_callback = HFCheckpointAndLogCallback(
        runs_repo=training_args.hf_runs_repo,
        stage_name=training_args.hf_stage_name,
        run_log_dir=training_args.run_log_dir or os.path.join(training_args.output_dir, "logs"),
        token=os.environ.get("HF_TOKEN"),
        private=training_args.hf_hub_private,
        sync_every_n_saves=training_args.hf_sync_every_n_saves,
        sync_logs_interval_steps=training_args.hf_sync_logs_interval_steps,
        keep_remote_checkpoints=training_args.hf_keep_remote_checkpoints,
        difficulty_cache_saver=lambda p: trainer_holder["trainer"].save_difficulty_cache(p)
        if "trainer" in trainer_holder else None,
        tb_dir=os.path.join(training_args.output_dir, "runs"),
        enabled=training_args.hf_sync_enable,
        extra_config={
            "model_id": model_args.model_id,
            "rl_loss_type": training_args.rl_loss_type,
            "advantage_scale": training_args.advantage_scale,
            "beta": training_args.beta,
            "num_generations": training_args.num_generations,
            "max_completion_length": training_args.max_completion_length,
            "nframes": data_args.nframes,
            "min_phase_nframes": data_args.min_phase_nframes,
        },
    )

    trainer = QwenGRPOTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        callbacks=[hf_callback],
        difficulty_cache_path=dc_path,
        **data_module,
    )
    trainer_holder["trainer"] = trainer

    if resume_ckpt:
        rank0_print(f"Resuming GRPO/RLVR training from: {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        trainer.train()

    trainer.save_state()
    if getattr(training_args, "process_index", 0) == 0:
        trainer.save_difficulty_cache(dc_path)
    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_dict(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora(model.named_parameters(), require_grad_only=True)

        if getattr(training_args, "process_index", 0) == 0:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            processor.save_pretrained(training_args.output_dir)
            if non_lora_state_dict:
                torch.save(
                    non_lora_state_dict,
                    os.path.join(training_args.output_dir, "non_lora_state_dict.bin"),
                )
    else:
        safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
