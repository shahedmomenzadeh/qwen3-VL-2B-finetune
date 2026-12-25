import json
import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig

from qwen_vl_utils import process_vision_info

from constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    LLAVA_IMAGE_TOKEN,
    LLAVA_VIDEO_TOKEN,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
)

logger = logging.getLogger(__name__)

# Qwen3-VL: patch_size=16, spatial_merge_size=2 -> 32x32 = 1024 pixels per visual token.
QWEN3_PIXEL_UNIT = 32 * 32
_PHASE_QTYPES = {
    "boundary_detection",
    "temporal_localization",
    "timestamp_to_phase",
    "contextual_phase_recognition",
}


def align_qwen3_pixels(pixels: Optional[int], unit: int = QWEN3_PIXEL_UNIT) -> Optional[int]:
    """Snap a pixel budget to a positive multiple of 32*32=1024 for Qwen3-VL."""
    if pixels is None:
        return None
    p = int(pixels)
    if p <= 0:
        return unit
    aligned = max(unit, (p // unit) * unit)
    return aligned


@lru_cache(maxsize=8)
def load_video_meta_cache(cache_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Load and cache video_meta_cache.json built by prepare_optimized_datasets.py."""
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            logger.info("Loaded video_meta_cache from %s (%d entries)", cache_path, len(data))
            return data
    except Exception as exc:
        logger.warning("Failed to load video_meta_cache from %s: %s", cache_path, exc)
    return {}


def lookup_video_meta(
    meta_cache: Optional[Dict[str, Dict[str, Any]]],
    video_path: str,
    rel_path: Optional[str] = None,
    dataset_tag: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Lookup cached metadata without colliding on bare clip basenames."""
    if not meta_cache:
        return None
    candidates: List[str] = []
    if rel_path:
        norm_rel = rel_path.replace("\\", "/").lstrip("/")
        if dataset_tag:
            candidates.append(f"{dataset_tag}::{norm_rel}")
        candidates.append(norm_rel)
    norm_full = video_path.replace("\\", "/")
    for marker in ("Train/", "Validation/", "Test/"):
        idx = norm_full.find(marker)
        if idx != -1:
            tail = norm_full[idx:]
            if dataset_tag:
                candidates.append(f"{dataset_tag}::{tail}")
            candidates.append(tail)
            break
    candidates.append(norm_full)
    for k in candidates:
        if k in meta_cache and isinstance(meta_cache[k], dict):
            return meta_cache[k]
    return None


def resolve_effective_nframes(
    default_nframes: Optional[int],
    *,
    source: str = "",
    question_type: str = "",
    is_full_video: bool = False,
    is_phase_task: bool = False,
    full_video_nframes: Optional[int] = None,
    min_phase_nframes: Optional[int] = None,
    task_adaptive: bool = True,
) -> Optional[int]:
    """Compute task-adaptive frame budget (full video vs phase clips vs general clips)."""
    if default_nframes is None:
        return None
    nf = int(default_nframes)
    if not task_adaptive:
        return nf

    qt = (question_type or "").strip().lower()
    src = (source or "").strip().lower()
    if is_full_video or qt == "full_video_narration" or "full_video" in src:
        if full_video_nframes is not None and int(full_video_nframes) > 0:
            return int(full_video_nframes)
        return nf

    if is_phase_task or qt in _PHASE_QTYPES or "coldstart_ph" in src or "ph_clip" in src:
        if min_phase_nframes is not None and int(min_phase_nframes) > 0:
            return max(nf, int(min_phase_nframes))
        return nf

    return nf


def replace_image_tokens(input_string, is_video=False):
    if is_video:
        pattern = r'\n*' + re.escape(LLAVA_VIDEO_TOKEN) + r'\n*'
        replacement = VISION_START_TOKEN + DEFAULT_VIDEO_TOKEN + VISION_END_TOKEN
    else:
        pattern = r'\n*' + re.escape(LLAVA_IMAGE_TOKEN) + r'\n*'
        replacement = VISION_START_TOKEN + DEFAULT_IMAGE_TOKEN + VISION_END_TOKEN

    return re.sub(pattern, replacement, input_string)


def llava_to_openai(conversations, is_video=False):
    role_mapping = {"human": "user", "gpt": "assistant"}

    transformed_data = []
    for conversation in conversations:
        transformed_content = replace_image_tokens(conversation["value"], is_video=is_video)
        transformed_entry = {
            "role": role_mapping.get(conversation["from"], conversation["from"]),
            "content": transformed_content,
        }
        if "reasoning" in conversation:
            transformed_entry["reasoning"] = conversation["reasoning"]
        transformed_data.append(transformed_entry)

    return transformed_data


def truncate_sequence(input_ids, labels, max_length, eos_token_id):
    if input_ids.size(0) <= max_length:
        return input_ids, labels

    input_ids = input_ids[: max_length - 1]
    labels = labels[: max_length - 1]

    if eos_token_id is not None:
        input_ids = torch.cat([input_ids, torch.tensor([eos_token_id], dtype=input_ids.dtype)])
        labels = torch.cat([labels, torch.tensor([eos_token_id], dtype=labels.dtype)])

    return input_ids, labels


def pad_sequence(sequences, padding_side='right', padding_value=0):
    """
    Pad a list of sequences to the same length.
    sequences: list of tensors in [seq_len, *] shape
    """
    assert padding_side in ['right', 'left']
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for i, seq in enumerate(sequences):
        length = seq.size(0)
        if padding_side == 'right':
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output


def get_mm_token_type_ids(inputs, input_ids):
    mm_token_type_ids = inputs.get("mm_token_type_ids")
    if mm_token_type_ids is None:
        return torch.zeros_like(input_ids, dtype=torch.long)
    return mm_token_type_ids.to(dtype=torch.long)


@lru_cache(maxsize=32)
def get_qwen_multimodal_settings(model_id_or_path):
    model_type = AutoConfig.from_pretrained(model_id_or_path).model_type
    if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"}:
        return model_type, 16, True
    return model_type, 14, False


def use_default_system_message(model_type):
    return model_type in {"qwen2_vl", "qwen2_5_vl"}


def chat_template_uses_reasoning_prefill(processor, model_type=None):
    template = getattr(processor, "chat_template", None)
    if not template and hasattr(processor, "tokenizer"):
        template = getattr(processor.tokenizer, "chat_template", None)
    template = template or ""
    supported_model_types = {"qwen3_vl", "qwen3_5", "qwen3_5_moe"}
    if model_type not in supported_model_types:
        return False
    return (
        "reasoning_content" in template
        and "<think>" in template
        and "add_generation_prompt" in template
        and "<|im_start|>assistant" in template
    )


def model_supports_optional_reasoning(model_type):
    return model_type in {"qwen3_5", "qwen3_5_moe"}


def format_assistant_response(
    content,
    reasoning=None,
    *,
    enable_reasoning=False,
    use_reasoning_prefill=False,
    use_closed_think_prefill=False,
):
    if use_closed_think_prefill:
        return "<think>\n\n</think>\n\n", content.lstrip("\n")

    if not enable_reasoning or not isinstance(reasoning, str) or not reasoning.strip():
        return "", content

    reasoning = reasoning.strip("\n")
    content = content.lstrip("\n")

    if use_reasoning_prefill:
        return "<think>\n", f"{reasoning}\n</think>\n\n{content}"

    return "", f"<think>\n{reasoning}\n</think>\n\n{content}"


def get_image_info(image_path, min_pixel, max_pixel, width, height, image_patch_size):
    content = {
        "type": "image",
        "image": image_path,
        "min_pixels": min_pixel,
        "max_pixels": max_pixel,
    }

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height

    messages = [{"role": "user", "content": [content]}]
    image_input, _ = process_vision_info(messages, image_patch_size=image_patch_size)
    return image_input[0]


def probe_total_frames(
    video_path: str,
    meta_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    rel_path: Optional[str] = None,
    dataset_tag: Optional[str] = None,
) -> Optional[int]:
    """Return total frames using cache first, then OpenCV header, then decord (no double-open!)."""
    meta = lookup_video_meta(meta_cache, video_path, rel_path=rel_path, dataset_tag=dataset_tag)
    if meta is not None and int(meta.get("total_frames", 0)) > 0:
        return int(meta["total_frames"])

    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if total > 0:
            return total
    except Exception:
        pass

    try:
        from decord import VideoReader, cpu

        vr = VideoReader(video_path, ctx=cpu(0))
        return len(vr)
    except Exception:
        pass
    return None


def get_video_info(
    video_path,
    min_pixels,
    max_pixels,
    width,
    height,
    fps,
    nframes,
    image_patch_size,
    return_video_metadata=False,
    *,
    meta_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    rel_path: Optional[str] = None,
    dataset_tag: Optional[str] = None,
    enforce_qwen3_pixel_align: bool = True,
):
    if enforce_qwen3_pixel_align and image_patch_size == 16:
        min_pixels = align_qwen3_pixels(min_pixels)
        max_pixels = align_qwen3_pixels(max_pixels)
        if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
            min_pixels = max_pixels

    content = {
        "type": "video",
        "video": video_path,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
    }

    if fps is not None:
        content["fps"] = fps
    elif nframes is not None:
        # Floor to even FRAME_FACTOR=2 to avoid smart_nframes overshooting total frame count.
        total = probe_total_frames(
            video_path, meta_cache=meta_cache, rel_path=rel_path, dataset_tag=dataset_tag
        )
        if total is not None and total >= 2:
            content["nframes"] = max(2, min(int(nframes), int(total)) // 2 * 2)
        else:
            content["nframes"] = max(2, int(nframes) // 2 * 2)
    else:
        content["fps"] = 1.0

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height

    messages = [{"role": "user", "content": [content]}]

    _, video_input, video_kwargs = process_vision_info(
        messages,
        return_video_kwargs=True,
        image_patch_size=image_patch_size,
        return_video_metadata=return_video_metadata,
    )

    return video_input[0], video_kwargs


# ── Tensor-Space Video Augmentation / Grounding Helpers (Zero Re-Decode) ─────

def apply_noisy_video_patches(
    pixel_values_videos: torch.Tensor,
    video_grid_thw: torch.Tensor,
    noise_std: float = 0.05,
    frame_drop_prob: float = 0.08,
    brightness_jitter: float = 0.06,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    NoisyRollout perturbation in patch-tensor space (smoke/blur/glare proxy):
      - Mild additive Gaussian noise + brightness scale jitter.
      - Optional small fraction of temporal patch slices damped/jittered.
    Returns a perturbed clone without modifying the input tensor.
    """
    out = pixel_values_videos.clone()
    if noise_std > 0.0:
        noise = torch.randn(
            out.shape, dtype=out.dtype, device=out.device, generator=generator
        ) * float(noise_std)
        out = out + noise
    if brightness_jitter > 0.0:
        scale = 1.0 + (
            (torch.rand(1, device=out.device, generator=generator).item() * 2.0 - 1.0)
            * float(brightness_jitter)
        )
        out = out * scale

    if frame_drop_prob > 0.0 and video_grid_thw is not None and video_grid_thw.ndim == 2:
        offset = 0
        for row in video_grid_thw.tolist():
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            n_rows = t * h * w
            if n_rows <= 0 or offset + n_rows > out.shape[0] or t < 2:
                offset += max(0, n_rows)
                continue
            hw = h * w
            keep = torch.rand(t, device=out.device, generator=generator) >= float(frame_drop_prob)
            if not keep.any():
                keep[0] = True
            view = out[offset : offset + n_rows].view(t, hw, -1)
            view[~keep] = 0
            offset += n_rows
    return out


def mask_video_patches_for_papo(
    pixel_values_videos: torch.Tensor,
    video_grid_thw: Optional[torch.Tensor] = None,
    mask_ratio: float = 0.6,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    PAPO (Perception-Aware Policy Optimization) visual masking:
    Randomly zeroes ~`mask_ratio` of patch rows per video block while keeping tensor shape
    and `video_grid_thw` identical, producing the degraded view V_mask for implicit perception KL.
    """
    ratio = max(0.05, min(0.95, float(mask_ratio)))
    out = pixel_values_videos.clone()
    if video_grid_thw is None or video_grid_thw.ndim != 2:
        keep_mask = torch.rand(out.shape[0], device=out.device, generator=generator) >= ratio
        if not keep_mask.any():
            keep_mask[0] = True
        out[~keep_mask] = 0
        return out

    offset = 0
    for row in video_grid_thw.tolist():
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        n_rows = t * h * w
        if n_rows <= 0 or offset + n_rows > out.shape[0]:
            offset += max(0, n_rows)
            continue
        keep_mask = torch.rand(n_rows, device=out.device, generator=generator) >= ratio
        if not keep_mask.any():
            keep_mask[0] = True
        block = out[offset : offset + n_rows]
        block[~keep_mask] = 0
        offset += n_rows
    return out


def shuffle_video_temporal_order(
    pixel_values_videos: torch.Tensor,
    video_grid_thw: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Zero-decode temporal derangement of Qwen3-VL patch blocks for Selective T-GRPO:
    Splits each video block into (t, h*w, D) temporal slices and applies a non-identity
    permutation across t (when t >= 2), preserving `video_grid_thw` and spatial layout.
    """
    if video_grid_thw is None or video_grid_thw.ndim != 2:
        return pixel_values_videos.clone()
    out = pixel_values_videos.clone()
    offset = 0
    for row in video_grid_thw.tolist():
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        n_rows = t * h * w
        if n_rows <= 0 or offset + n_rows > out.shape[0]:
            offset += max(0, n_rows)
            continue
        if t >= 2:
            hw = h * w
            view = out[offset : offset + n_rows].view(t, hw, -1)
            perm = torch.randperm(t, device=out.device, generator=generator)
            # Guarantee non-identity permutation
            if torch.equal(perm, torch.arange(t, device=out.device)):
                perm = torch.roll(perm, shifts=1)
            out[offset : offset + n_rows] = view[perm].reshape(n_rows, -1)
        offset += n_rows
    return out


def samples_per_class_from_ids(label_ids, num_classes):
    counts = torch.bincount(
        torch.as_tensor(label_ids, dtype=torch.long),
        minlength=num_classes,
    )
    return counts.tolist()
