import argparse
import os
from utils import get_model_name_from_path, load_pretrained_model


def merge_lora(args):
    model_name = get_model_name_from_path(args.model_path)
    processor, model = load_pretrained_model(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name=model_name,
        device_map=args.device_map,
        load_8bit=args.load_in_8bit,
        load_4bit=args.load_in_4bit,
        dtype=args.dtype,
    )

    os.makedirs(args.save_model_path, exist_ok=True)
    # Persist explicit dtype in config so downstream loaders preserve bfloat16.
    if args.dtype in ("bfloat16", "float16", "float32") and not args.load_in_8bit and not args.load_in_4bit:
        model.config.dtype = args.dtype

    model.save_pretrained(args.save_model_path, safe_serialization=args.safe_serialization)
    processor.save_pretrained(args.save_model_path)
    print(f"Merged model saved to {args.save_model_path} (dtype={next(model.parameters()).dtype})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, required=True)
    parser.add_argument("--save-model-path", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32", "auto"],
                        help="Precision for loading & saving merged model (default: bfloat16).")
    parser.add_argument("--device-map", type=str, default="cpu")
    parser.add_argument("--safe-serialization", action='store_true')
    parser.add_argument("--load-in-8bit", action='store_true', help="Load base model in 8-bit before merging")
    parser.add_argument("--load-in-4bit", action='store_true', help="Load base model in 4-bit before merging")

    args = parser.parse_args()

    merge_lora(args)
