"""Image-only StarVector comparator using its packaged tokenizer, CLIP and StarCoder weights."""

import argparse
import json
import sys
from pathlib import Path
from time import monotonic

import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from transformers import (
    GPT2Tokenizer,
    GPTBigCodeConfig,
    GPTBigCodeForCausalLM,
    set_seed,
)

from .sources import LOCK, MODELS, checkout, verify


def load_star(device):
    sys.path.insert(0, str(checkout("star-vector")))
    from starvector.model.models.starvector_base import StarVectorBase
    from starvector.model.models.starvector_v1 import StarVectorStarCoder
    from starvector.model.starvector_arch import StarVectorConfig

    folder = MODELS / "star"
    verify("star")
    config = StarVectorConfig.from_pretrained(folder, local_files_only=True)
    dtype = torch.bfloat16

    # This distribution bundles the full transformer. Avoid the upstream constructor's
    # redundant call to a separate StarCoder repository and remote Python modules.
    class OfflineStar(StarVectorStarCoder):
        def __init__(self):
            StarVectorBase.__init__(self, config, model_precision=dtype)

        def _get_svg_transformer(self, cfg, **kwargs):
            model = nn.Module()
            model.tokenizer = GPT2Tokenizer.from_pretrained(folder, local_files_only=True)
            model.prompt = "<svg"
            settings = GPTBigCodeConfig(
                vocab_size=len(model.tokenizer),
                n_positions=cfg.max_position_embeddings,
                n_embd=cfg.hidden_size,
                n_head=cfg.num_attention_heads,
                n_layer=cfg.num_hidden_layers,
                multi_query=cfg.multi_query,
                bos_token_id=model.tokenizer.bos_token_id,
                eos_token_id=model.tokenizer.eos_token_id,
                pad_token_id=model.tokenizer.pad_token_id,
            )
            model.transformer = GPTBigCodeForCausalLM(settings)
            return model

    with torch.device("meta"):
        model = OfflineStar()
    state = {}
    for file in LOCK["hf"]["star"]["weights"]:
        for name, tensor in load_file(folder / file).items():
            state[name.removeprefix("model.")] = (
                tensor.to(dtype) if tensor.is_floating_point() else tensor
            )
    prefix = "svg_transformer.transformer."
    state[prefix + "lm_head.weight"] = state[prefix + "transformer.wte.weight"]
    model.load_state_dict(state, assign=True, strict=True)
    model.svg_transformer.transformer.tie_weights()
    # Nonpersistent attention masks must live on the actual device.
    for module in model.modules():
        for key, buf in list(module.named_buffers(recurse=False)):
            if buf.is_meta:
                if key != "bias" or buf.dtype != torch.bool or buf.shape[-1] != buf.shape[-2]:
                    raise RuntimeError(f"Unknown nonpersistent buffer: {key} {buf.shape}")
                setattr(module, key, torch.ones(buf.shape, dtype=torch.bool).tril())
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    model = load_star(device)
    print("Strict load complete", flush=True)
    image = Image.open(args.input).convert("RGB")
    pixels = model.image_encoder.process_images([image])[0].to(device)
    t = monotonic()
    with torch.inference_mode():
        response = model.generate_im2svg_grpo(
            {"image": pixels}, max_length=args.max_length, num_beams=1, use_nucleus_sampling=False
        )
    tokens = response["outputs"][0].tolist()
    raw = response["raw_svg"][0]
    info = dict(
        device=device,
        seed=42,
        input=args.input.name,
        checkpoint=LOCK["hf"]["star"]["revision"],
        load_and_prepare_s=t - start,
        generate_s=monotonic() - t,
        wall_s=monotonic() - start,
        limit=args.max_length,
        greedy=True,
        returned=1,
        sampled=1,
        tokens=len(tokens),
        closed=raw.rstrip().endswith("</svg>"),
    )
    (args.output / "tokens.json").write_text(json.dumps(tokens))
    (args.output / "raw.txt").write_text(raw)
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
