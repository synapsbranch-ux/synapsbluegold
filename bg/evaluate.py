"""Re-decode all samples. Reject truncation, invalid SVG and blank renders before scoring."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .sources import checkout
from .svg import NS, background, parse, render, serialize


def compare(reference, actual):
    # Reference is white-matted and may have antialiased boundaries.
    a = np.asarray(reference.convert("RGB"), dtype=np.float32)
    b = np.asarray(background(actual, "white"), dtype=np.float32)
    aa, bb = [np.min(im, axis=2) < 240 for im in (a, b)]
    if not bb.any():
        raise ValueError("No foreground on white")
    return dict(
        mae=float(np.abs(a - b).mean()), silhouette_iou=float((aa & bb).sum() / (aa | bb).sum())
    )


def omni_sequences(folder, info):
    import torch

    src = checkout("OmniSVG")
    sys.path.insert(0, str(src))
    from tokenizer import SVGTokenizer

    decoder = SVGTokenizer(src / "config.yaml", model_size=info["size"])
    for ids in json.loads((folder / "tokens.json").read_text()):
        if decoder.EOS_TOKEN_ID not in ids:
            yield None, "truncated"
            continue
        try:
            payload = ids[: ids.index(decoder.EOS_TOKEN_ID)]
            seq = torch.tensor([[decoder.BOS_TOKEN_ID, *payload, decoder.EOS_TOKEN_ID]])
            paths, colors = decoder.raster_svg(decoder.process_generated_tokens(seq))
            if len(paths[0]) != len(colors):
                raise ValueError("Unmatched paint tokens")
            raw = decoder.apply_colors_to_svg(paths[0], colors).to_str()
        except Exception as exc:
            yield None, "decode: " + str(exc)
        else:
            yield raw, None


def evaluate(folder, reference):
    info = json.loads((folder / "run.json").read_text())
    if "size" in info:
        sequences = omni_sequences(folder, info)
    else:
        raw = (folder / "raw.txt").read_text().strip()
        sequences = [(raw, None) if info["closed"] else (None, "truncated")]
    rows = []
    for i, (raw, error) in enumerate(sequences):
        entry = dict(candidate=i + 1)
        rows.append(entry)
        if error:
            entry["error"] = error
            continue
        try:
            if raw.startswith("<svg ") and "xmlns=" not in raw.partition(">")[0]:
                raw = raw.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
                entry["added_namespace"] = True
            tree = parse(raw)
            img = render(raw)
            entry.update(
                ids=len(tree.xpath("//*[@id]")),
                paths=len(list(tree.iter(NS + "path"))),
                text=[e.text for e in tree.iter(NS + "text")],
                viewBox=tree.get("viewBox"),
            )
            if reference:
                with Image.open(reference) as ref:
                    entry.update(compare(ref, img))
            (folder / f"decoded-{i + 1}.svg").write_bytes(serialize(tree))
            background(img, "white").save(folder / f"decoded-{i + 1}.png")
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
    result = dict(candidates=rows)
    if reference:
        valid = [r for r in rows if "error" not in r]
        result["rank_by_mae"] = [r["candidate"] for r in sorted(valid, key=lambda r: r["mae"])]
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.reference)
