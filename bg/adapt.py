"""Short 4B LoRA integration test. Reuse OmniSVG data processing, PEFT and HF Trainer."""

import argparse
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from .sources import LOCK, MODELS, checkout, digest
from .weights import load

DATA = Path("work/codec/data")
PROJECTIONS = r"model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj"


def restore(base, path, size):
    record = json.loads((path / "bluegold.json").read_text())
    if (
        size != "4B"
        or record["base"] != LOCK["hf"][size]
        or record["processor"] != LOCK["hf"]["vl3"]
        or record["git"] != LOCK["git"]
    ):
        raise ValueError("Incorrect base, processor or code revision")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if digest(path / name) != record["sha256"][name]:
            raise ValueError("Incorrect adapter hash")
    return PeftModel.from_pretrained(base, path, is_trainable=False).eval()


def examples(train, config, processor, split):
    from utils import OmniSVGDataset

    dataset = OmniSVGDataset(
        meta_file=str(DATA / (split + "_meta.csv")),
        svg_folder=str(DATA / "svg"),
        png_folder=str(DATA / "png"),
        processor=processor,
        train_config=config.training,
        token_config=config.tokenization,
    )
    dataset.mask_probability = 0
    records = json.loads((DATA / "manifest.json").read_text())
    approved = [r for r in records if r["split"] == split]
    if list(dataset.meta_df.id) != [r["id"] for r in approved]:
        raise ValueError("Missing or filtered sample")
    collate = train.create_collate_fn(processor)
    for i, r in enumerate(approved):
        for key, ext in [("normalized", "svg"), ("png", "png")]:
            if digest(DATA / ext / (r["id"] + "." + ext)) != r[key]:
                raise ValueError("Unverified example")
        text, image, ids = dataset._get_local_sample(i)  # avoid silent retry on another row
        if (
            not 2 < len(ids) <= 2048
            or ids[0] != 196998
            or ids[-1] != 196999
            or len(ids) != r["len_pix"] + 2
        ):
            raise ValueError("Bad target")
        # 4B only. Align command, coordinate, arc and color offsets with inference.
        ids = [ids[0], *[x + 1 for x in ids[1:-1]], ids[-1]]
        if not all(151939 <= n < 196998 for n in ids[1:-1]):
            raise ValueError("Unexpected payload")
        for task in ("image", "text"):
            messages, seqs, kinds = collate([(text, image, ids)])
            if kinds != [task]:
                raise ValueError("Unexpected task routing")
            x, mask, pixels, grid, labels, _ = train.process_mixed_batch(
                messages, seqs, kinds, processor, config
            )
            if labels[labels != -100].tolist() != ids or (labels[mask == 0] != -100).any():
                raise ValueError("Truncated or incorrectly masked target")
            active = mask[0].bool()
            # Remove left padding at batch one. The masked instruction is preserved.
            batch = dict(
                input_ids=x[:, active], attention_mask=mask[:, active], labels=labels[:, active]
            )
            if task == "image":
                count = int(grid.prod().item()) // processor.image_processor.merge_size**2
                if pixels is None or int((x == 151655).sum()) != count:
                    raise ValueError("Misaligned visual condition")
                batch.update(pixel_values=pixels, image_grid_thw=grid)
            yield r["id"], task, batch


class GradientCheck(TrainerCallback):
    def __init__(self):
        self.steps = []

    def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
        targets = {id(p) for p in model.parameters() if p.requires_grad}
        actual = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if targets != actual or any(
            p.grad is not None for p in model.parameters() if not p.requires_grad
        ):
            raise ValueError("Optimizer or frozen parameter mismatch")
        norms = torch.stack(
            [
                p.grad.float().norm()
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
        )
        if len(norms) != len(targets) or not torch.isfinite(norms).all() or not norms.any():
            raise ValueError("Missing, nonfinite or zero adapter gradient")
        self.steps.append(dict(tensors=len(norms), norm=float(norms.norm())))


@torch.inference_mode()
def probe(net, batch):
    net.eval()
    x = {k: v.to(net.device) for k, v in batch.items()}
    out = net(**x, use_cache=False)
    first = int((x["labels"][0] != -100).nonzero()[0].item()) - 1
    return out.loss.item(), out.logits[0, first].float().cpu().contiguous().clone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "fit", "reload"])
    parser.add_argument("--output", type=Path, default=Path("work/lora"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 32:
        parser.error("This command is for short smoke runs")
    src = checkout("OmniSVG-train")
    sys.path.insert(0, str(src))
    import train

    config = train.OmniSVGConfig(config_dir=src / "configs", model_size="4B")
    set_seed(42)
    processor = AutoProcessor.from_pretrained(MODELS / "vl3", local_files_only=True, use_fast=False)
    splits = {s: list(examples(train, config, processor, s)) for s in ("train", "val")}
    batches = {s: [x for _, t, x in items if t == "text"] for s, items in splits.items()}
    if args.action == "check":
        for s, items in splits.items():
            for name, task, x in items:
                print(s, name, task, x["input_ids"].numel(), int((x["labels"] != -100).sum()))
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load(train.SketchDecoder, "4B", device)
    base = model.transformer
    base.config.use_cache = False
    base.config._name_or_path = base.name_or_path = LOCK["hf"]["4B"]["repo"]
    folder = args.output / "adapter"
    fixed = batches["train"][0]
    validation = batches["val"][0]
    if args.action == "reload":
        net = restore(base, folder, "4B")
        saved = torch.load(args.output / "probes.pt", map_location="cpu", weights_only=True)
        loss, after = probe(net, fixed)
        with net.disable_adapter():
            _, initial = probe(net, fixed)
        for observed, key in ((after, "after"), (initial, "before")):
            torch.testing.assert_close(observed, saved[key], rtol=0, atol=0)
        print("Exact reload and disabled-base logit matches", loss)
        (args.output / "reload.json").write_text(
            json.dumps(dict(loss=loss, reload=True, disabled=True)) + "\n"
        )
        return
    if sum(1 for n, m in base.named_modules() if re.fullmatch(PROJECTIONS, n)) != 144:
        raise ValueError("Expected exactly four language attention projections per layer")
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    start = time.monotonic()
    initial, before = probe(base, fixed)
    valid0, _ = probe(base, validation)
    net = get_peft_model(
        base,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=PROJECTIONS, bias="none"),
        revision=LOCK["hf"]["4B"]["revision"],
    )
    trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in n or ".self_attn." not in n for n, p in trainable):
        raise ValueError("Unexpected trainable parameters")
    # The trainer would otherwise serialize two large frozen embedding matrices
    # into each state checkpoint because the foundation vocabulary differs.
    net.save_pretrained = partial(net.save_pretrained, save_embedding_layers=False)
    net.print_trainable_parameters()
    callback = GradientCheck()
    # Single-example text overfit test, with separate validation. No test assets here.
    opts = TrainingArguments(
        output_dir=str(args.output / "state"),
        per_device_train_batch_size=1,
        max_steps=args.steps,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        save_steps=args.steps,
        report_to="none",
        label_names=["labels"],
        logging_steps=1,
        remove_unused_columns=False,
        save_safetensors=True,
        seed=42,
        use_cpu=device == "cpu",
        dataloader_pin_memory=False,
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=net,
        args=opts,
        train_dataset=[fixed],
        data_collator=lambda rows: rows[0],
        callbacks=[callback],
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if not callback.steps:
        raise ValueError("No update")
    final, after = probe(net, fixed)
    valid1, _ = probe(net, validation)
    if torch.equal(before, after):
        raise ValueError("No change to probe logits")
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    torch.save(dict(before=before, after=after), args.output / "probes.pt")
    record = dict(
        base=LOCK["hf"]["4B"],
        processor=LOCK["hf"]["vl3"],
        git=LOCK["git"],
        fixture="notch",
        validation="gate",
        seed=42,
        device=device,
        steps=args.steps,
        trainable=sum(p.numel() for n, p in trainable),
        elapsed_s=time.monotonic() - start,
        gradient_checks=callback.steps,
        train_loss=[initial, final],
        val_loss=[valid0, valid1],
        generation="OmniSVG config.yaml, 4B, unmodified generation IDs",
        sha256={
            f: digest(folder / f) for f in ["adapter_model.safetensors", "adapter_config.json"]
        },
    )
    (folder / "bluegold.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Train", initial, final, "Val", valid0, valid1)


if __name__ == "__main__":
    main()
