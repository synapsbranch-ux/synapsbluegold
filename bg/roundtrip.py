"""Run the actual 4B training encoder and inference decoder in independent processes."""

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import ImageChops, ImageStat

from .sources import checkout, digest
from .svg import NS, background, parse, render

OUT = Path("work/codec")
DATA = OUT / "data"


def features(raw):
    root = parse(raw)
    return dict(
        viewBox=root.get("viewBox"),
        ids=len(root.xpath("//*[@id]")),
        text=[n.text for n in root.iter(NS + "text")],
        groups=len(list(root.iter(NS + "g"))),
        paths=len(list(root.iter(NS + "path"))),
        gradients=len(list(root.iter(NS + "linearGradient"))),
    )


def preview(path):
    image = render(path.read_bytes(), trusted=True)
    image.save(path.with_suffix(".png"))
    return image


def distance(x, y):
    return round(
        sum(
            ImageStat.Stat(
                ImageChops.difference(background(x, "white"), background(y, "white"))
            ).mean
        )
        / 3,
        3,
    )


def encode():
    src = checkout("OmniSVG-train")
    sys.path.insert(0, str(src))
    from deepsvg.svglib.svg import SVG
    from preprocess_svg import process_single_file
    from utils import SVGTokenizer, TokenizationConfig

    cfg = TokenizationConfig.from_yaml(src / "configs/tokenization.yaml", "4B")
    encoder = SVGTokenizer(cfg)
    smoke = [json.loads(line) for line in Path("samples/smoke.jsonl").read_text().splitlines()]
    items = [
        dict(id=p.stem, source=str(p), split="held-out")
        for p in [
            Path("samples/frames.svg"),
            *sorted(Path("samples/eval").glob("*.svg")),
            Path("samples/layout/label-01.svg"),
        ]
    ] + smoke
    records = []
    for item in items:
        name = item["id"]
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        source = Path(item["source"])
        raw = source.read_bytes()
        normalized = folder / "normalized.svg"
        row = dict(**item, original=features(raw), source_hash=digest(source))
        records.append(row)
        im = render(raw, trusted=True)
        im.save(folder / "original.png")
        try:
            if not process_single_file(str(source), str(normalized), 1.0, 200, 200, False, 5):
                normalized.unlink(missing_ok=True)
                row["error"] = "preprocess_failed"
                continue
            row["normalized"] = features(normalized.read_bytes())
            row["normalize_mae"] = distance(im, preview(normalized))
            svg = SVG.load_svg(str(normalized))
            tensors, colors = svg.to_tensor(concat_groups=False, PAD_VAL=0)
            row["omitted_groups"] = len(svg.svg_path_groups) - len(tensors)
            raw_ids = encoder.tokenize_svg_tensors(tensors, colors)
            if not len(raw_ids):
                row["error"] = "empty_target"
                continue
            row["len_pix"] = len(raw_ids)
            if len(raw_ids) + 2 > 2048:
                row["error"] = "overlength"
                continue
            tokens = encoder.add_special_tokens(raw_ids)
            (folder / "target.json").write_text(json.dumps(tokens.tolist()))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
    (OUT / "encoding.json").write_text(json.dumps(records, indent=2))


def decode():
    src = checkout("OmniSVG")
    sys.path.insert(0, str(src))
    import torch
    from tokenizer import SVGTokenizer

    decoder = SVGTokenizer(src / "config.yaml", model_size="4B")
    records = json.loads((OUT / "encoding.json").read_text())
    for row in records:
        if "error" in row:
            continue
        folder = OUT / row["id"]
        ids = json.loads((folder / "target.json").read_text())
        source = preview_image(folder / "original.png")
        normal = preview_image(folder / "normalized.png")
        for name, delta in [("stock", 0), ("aligned", 1)]:
            result = row[name] = {}
            try:
                # Only the SVG payload is offset. Leave BOS/EOS and model weights intact.
                aligned = [ids[0], *[n + delta for n in ids[1:-1]], ids[-1]]
                pixels = decoder.process_generated_tokens(torch.tensor([aligned]))
                paths, colors = decoder.raster_svg(pixels)
                while len(colors) < len(paths[0]):
                    colors.append(decoder.config["colors"]["black_color_token"])
                svg = decoder.apply_colors_to_svg(paths[0], colors)
                path = folder / (name + ".svg")
                path.write_text(svg.to_str())
                result.update(features(path.read_bytes()))
                image = preview(path)
                result.update(
                    original_mae=distance(source, image), normalized_mae=distance(normal, image)
                )
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
    return records


def preview_image(path):
    from PIL import Image

    return Image.open(path).convert("RGBA")


def export(records):
    for folder in (DATA / "svg", DATA / "png"):
        folder.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        with (DATA / (split + "_meta.csv")).open("w", newline="") as out:
            csvout = csv.writer(out, lineterminator="\n")
            csvout.writerow(["id", "desc_en", "detail", "keywords", "len_pix"])
            for row in records:
                if row["split"] != split:
                    continue
                name = row["id"]
                if (
                    row.get("error")
                    or row["aligned"].get("error")
                    or row["omitted_groups"]
                    or row["aligned"]["original_mae"] > 10
                    or row["sha256"] != row["source_hash"]
                ):
                    raise ValueError("Smoke sample failed fidelity checks: " + name)
                shutil.copyfile(OUT / name / "normalized.svg", DATA / "svg" / (name + ".svg"))
                background(preview_image(OUT / name / "original.png"), "white").save(
                    DATA / "png" / (name + ".png")
                )
                csvout.writerow([name, row["prompt"], row["prompt"], name, row["len_pix"]])
    (DATA / "manifest.json").write_text(
        json.dumps(
            [
                dict(
                    id=r["id"],
                    split=r["split"],
                    family=r["family"],
                    source=r["source"],
                    sha256=r["source_hash"],
                    normalized=digest(DATA / "svg" / (r["id"] + ".svg")),
                    png=digest(DATA / "png" / (r["id"] + ".png")),
                    origin="BlueGold original geometric fixture, v1",
                    permission="MIT fixture",
                    render="CairoSVG 448x448 white",
                    len_pix=r["len_pix"],
                )
                for r in records
                if r["split"] in ("train", "val")
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    if "--encode" in sys.argv:
        encode()
    else:
        start = time.monotonic()
        subprocess.run([sys.executable, "-m", "bg.roundtrip", "--encode"], check=True)
        results = decode()
        (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print("Elapsed seconds", time.monotonic() - start, flush=True)
        export(results)
