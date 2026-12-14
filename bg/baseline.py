"""Run the pinned upstream CLI with a low-memory loader and generation telemetry."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import LogitsProcessor, set_seed

from .sources import LOCK, checkout
from .weights import load


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer", type=int, choices=range(5), default=4)
    parser.add_argument("--adapter", type=Path)
    options, rest = parser.parse_known_args()
    if options.adapter:
        options.adapter = options.adapter.resolve()
    for flag in ["--input", "--output"]:
        if flag not in rest:
            parser.error(f"{flag} is required")
        i = rest.index(flag) + 1
        rest[i] = str(Path(rest[i]).resolve())
    out = Path(rest[rest.index("--output") + 1])
    out.mkdir(parents=True, exist_ok=False)
    src = checkout("OmniSVG")
    sys.path.insert(0, str(src))
    os.chdir(src)
    import inference as api

    api.EXTRA_CANDIDATES_BUFFER = options.buffer
    api.DTYPE = torch.bfloat16
    set_seed(options.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.argv = ["inference.py", *rest]
    args = api.parse_args()
    if args.model_path or args.weight_path:
        parser.error("Use the pinned snapshots")
    if not 1 <= args.num_candidates <= 8 or not 1 <= args.max_length <= 2048:
        parser.error("Invalid generation budget")
    if args.task == "text-to-svg":
        cases = [s.strip() for s in Path(args.input).read_text().splitlines() if s.strip()]
    else:
        cases = [p for p in Path(args.input).iterdir() if p.suffix.lower() in api.SUPPORTED_FORMATS]
    if len(cases) != 1:
        parser.error("One prompt or image per run keeps timing and failure attribution unambiguous")
    record = dict(
        device=device,
        seed=options.seed,
        size=args.model_size,
        task=args.task,
        checkpoint=LOCK["hf"][args.model_size]["revision"],
        input=str(cases[0]) if args.task == "text-to-svg" else cases[0].name,
        requested=args.num_candidates,
        buffer=options.buffer,
        returned=0,
        adapter=options.adapter.name if options.adapter else None,
    )
    start = time.monotonic()

    def initialize(size, *_):
        decoder, processor = load(api.SketchDecoder, size, device)
        if options.adapter:
            from .adapt import restore

            decoder.transformer = restore(decoder.transformer, options.adapter, size)
        api.sketch_decoder, api.processor = decoder, processor
        api.tokenizer = processor.tokenizer
        api.svg_tokenizer = api.SVGTokenizer(api.CONFIG_PATH, model_size=size)
        api.current_model_size = size
        record["load_s"] = time.monotonic() - start
        generate = decoder.transformer.generate

        def measured(**kw):
            record["sampler"] = {k: v for k, v in kw.items() if not torch.is_tensor(v)}
            n = kw["input_ids"].shape[1]
            record["input_length"] = n
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            with torch.inference_mode():
                # One next-token vector per row is sufficient, even for image prompts.
                hook = decoder.transformer.get_output_embeddings().register_forward_pre_hook(
                    lambda module, inputs: (inputs[0][:, -1:, :],)
                )
                try:

                    class Progress(LogitsProcessor):
                        def __call__(self, input_ids, scores):
                            step = input_ids.shape[1] - n
                            if step > 0 and step % 32 == 0:
                                print(f"  {step} steps in {time.monotonic() - t:.2f}s", flush=True)
                                (out / "partial.json").write_text(
                                    json.dumps(input_ids[:, n:].cpu().tolist())
                                )
                            return scores

                    output = generate(**kw, logits_processor=[Progress()])
                finally:
                    hook.remove()
            raw = output[:, n:].cpu().tolist()
            record.update(
                sampled=len(raw),
                generate_s=time.monotonic() - t,
                peak_vram_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                eos=[api.EOS_TOKEN_ID in seq for seq in raw],
                lengths=[
                    seq.index(api.EOS_TOKEN_ID) + 1 if api.EOS_TOKEN_ID in seq else len(seq)
                    for seq in raw
                ],
            )
            (out / "tokens.json").write_text(json.dumps(raw))
            (out / "partial.json").unlink(missing_ok=True)
            return output

        decoder.transformer.generate = measured

    save = api.save_results

    def capture(candidates, *a, **kw):
        record["returned"] = len(candidates)
        return save(candidates, *a, **kw)

    api.save_results = capture
    api.load_models = initialize
    try:
        api.main()
    finally:
        record["wall_s"] = time.monotonic() - start
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    if not record["returned"]:
        raise SystemExit("No result from upstream. Inspect the log and retained tokens.")


if __name__ == "__main__":
    main()
