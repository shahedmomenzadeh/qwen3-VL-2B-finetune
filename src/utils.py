from pathlib import Path
from peft import PeftModel
import torch
from transformers import (
    BitsAndBytesConfig, 
    AutoProcessor, 
    AutoConfig, 
)
from model.load_model import load_qwen_vl_generation_model
import warnings
import os
import importlib
import inspect
from types import ModuleType
from typing import Callable, List

def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(dtype):
    if dtype is None or dtype == "auto":
        return "auto"
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]
    raise ValueError(f"Unsupported dtype={dtype!r}. Expected one of {sorted(_DTYPE_MAP)} or 'auto'.")


# This code is borrowed from LLaVA
def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, 
                          device_map="auto", device="cuda", use_flash_attn=False, dtype="bfloat16", **kwargs):
    load_kwargs = dict(kwargs)
    load_kwargs.setdefault("device_map", device_map)

    if device != "cuda":
        load_kwargs['device_map'] = {"": device}

    # Normalize caller dtype override without silently downgrading bf16 -> fp16 (P0-2 fix).
    explicit_dtype = load_kwargs.pop("torch_dtype", None)
    if explicit_dtype is not None and dtype == "bfloat16":
        resolved_dtype = resolve_torch_dtype(explicit_dtype)
    else:
        resolved_dtype = resolve_torch_dtype(dtype)

    if load_8bit:
        load_kwargs['load_in_8bit'] = True
    elif load_4bit:
        compute_dtype = resolved_dtype if isinstance(resolved_dtype, torch.dtype) else torch.bfloat16
        load_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        load_kwargs['dtype'] = resolved_dtype

    if use_flash_attn:
        load_kwargs['attn_implementation'] = 'flash_attention_2'

    if is_lora_model(model_path) and model_base is None:
        warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument.')
    if is_lora_model(model_path) and model_base is not None:
        lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
        if hasattr(lora_cfg_pretrained, 'quantization_config'):
            del lora_cfg_pretrained.quantization_config
        processor = AutoProcessor.from_pretrained(model_base)
        print(f'Loading base Qwen-VL model ({resolved_dtype})...')
        model = load_qwen_vl_generation_model(
            model_base,
            low_cpu_mem_usage=True,
            config=lora_cfg_pretrained,
            **load_kwargs,
        )
            
        token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
        if model.lm_head.weight.shape[0] != token_num:
            model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))
            model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))

        non_lora_path = os.path.join(model_path, 'non_lora_state_dict.bin')
        if os.path.exists(non_lora_path):
            print(f'Loading additional non-LoRA weights from {non_lora_path}...')
            try:
                non_lora_trainables = torch.load(non_lora_path, map_location='cpu', weights_only=True)
            except TypeError:
                non_lora_trainables = torch.load(non_lora_path, map_location='cpu')
            if non_lora_trainables:
                non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
                if any(k.startswith('model.model.') for k in non_lora_trainables):
                    non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
                # Match target model dtype when merging non-quantized weights
                if not load_8bit and not load_4bit and isinstance(resolved_dtype, torch.dtype):
                    non_lora_trainables = {
                        k: (v.to(dtype=resolved_dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                        for k, v in non_lora_trainables.items()
                    }
                load_res = model.load_state_dict(non_lora_trainables, strict=False)
                print(f'Loaded {len(non_lora_trainables)} non-LoRA tensors (missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)}).')
            else:
                print('non_lora_state_dict.bin is empty; skipping non-LoRA load.')
        else:
            print(f'No non_lora_state_dict.bin found in {model_path}; skipping non-LoRA load (e.g., frozen merger).')
    
        print('Loading LoRA weights...')
        model = PeftModel.from_pretrained(model, model_path)

        print('Merging LoRA weights...')
        model = model.merge_and_unload()

        # Verify final dtype when not quantized
        if not load_8bit and not load_4bit and isinstance(resolved_dtype, torch.dtype):
            model.to(dtype=resolved_dtype)

        print(f'Model Loaded! dtype={next(model.parameters()).dtype}')

    else:
        print(f"Loading model from {model_path} as a standard model. Adapter files were not found, so it can't be merged")
        processor = AutoProcessor.from_pretrained(model_path)
        config = AutoConfig.from_pretrained(model_path)

        model = load_qwen_vl_generation_model(
            model_path,
            low_cpu_mem_usage=True,
            config=config,
            **load_kwargs,
        )

    return processor, model

def is_lora_model(model_path: str | Path) -> bool:
    """
    Check if a model directory contains LoRA adapter files.
    """
    model_dir = Path(model_path)
    return (model_dir / 'adapter_config.json').exists() and (
        (model_dir / 'adapter_model.safetensors').exists()
        or (model_dir / 'adapter_model.bin').exists()
    )

def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
    
def load_reward_funcs(
    module_path: str = "train.reward_funcs",
    *,
    name_pred = lambda n: n.endswith("_reward"),
    obj_pred  = lambda o: callable(o),
    keep_order: bool = True
) -> List[Callable]:

    mod: ModuleType = importlib.import_module(module_path)
    
    members = inspect.getmembers(mod, predicate=obj_pred)

    reward_funcs = [(n, o) for n, o in members if name_pred(n)]

    if keep_order:
        reward_funcs.sort(key=lambda pair: inspect.getsourcelines(pair[1])[1])

    return [o for _, o in reward_funcs]
