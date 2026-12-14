"""Load the published SVG state strictly, without allocating a second Qwen checkpoint."""

from unittest.mock import patch

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .sources import MODELS, verify


def load(wrapper, size, device, *, training=False):
    verify(size)
    processor_path = MODELS / {"4B": "vl3", "8B": "vl7"}[size]
    processor = AutoProcessor.from_pretrained(
        processor_path, local_files_only=True, padding_side="left", use_fast=False
    )
    processor.tokenizer.padding_side = "left"
    config = AutoConfig.from_pretrained(
        processor_path,
        local_files_only=True,
        bos_token_id=196998,
        eos_token_id=196999,
        pad_token_id=151643,
        vocab_size=197000,
    )
    config._attn_implementation = "sdpa"
    cls = Qwen2_5_VLForConditionalGeneration
    # Both wrappers normally load generic Qwen tensors before replacing them.
    # Build only the shape of the existing architecture, with no extra embeddings.
    with init_empty_weights(), patch.object(cls, "from_pretrained", lambda *a, **k: cls(config)):
        decoder = wrapper(model_path=str(processor_path), pix_len=2048, text_len=800)
    state = torch.load(
        MODELS / size / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    decoder.load_state_dict(state, strict=True, assign=True)
    model = decoder.transformer
    for key, actual in [
        ("transformer.model.embed_tokens.weight", model.get_input_embeddings()),
        ("transformer.lm_head.weight", model.get_output_embeddings()),
    ]:
        tensor = actual.weight
        if (
            tensor.shape != (197000, config.hidden_size)
            or tensor.data_ptr() != state[key].data_ptr()
        ):
            raise ValueError(f"Bad SVG layer: {key}")
        if not torch.isfinite(tensor[-2:]).all() or not tensor[-2:].count_nonzero():
            raise ValueError(f"Invalid special tokens: {key}")
    if any(p.is_meta for p in decoder.parameters()):
        raise RuntimeError("Unloaded tensors")
    print("Strict SVG load:", len(state), "keys,", model.dtype, "on", device, flush=True)
    decoder.to(device=device, dtype=torch.bfloat16)
    decoder.requires_grad_(False)
    decoder.train(training)
    return decoder, processor
