"""Run local XML edits, typography and timing checks on original test fixtures only."""

import io
import json
import os
from pathlib import Path

from lxml import etree as ET
from PIL import Image
from playwright.sync_api import sync_playwright

from .sources import digest
from .svg import NS, changed, check_tint, node, parse, render, serialize, tint


def edit(row, before):
    if "colors" in row:
        return tint(before, row["target"], row["colors"])
    root = parse(before)
    node(root, row["target"]).set("fill", row["color"])
    return serialize(root)


def animated(before, row):
    root = parse(before)
    target = node(root, row["target"])
    dx, dy = row["translation"]
    ET.SubElement(
        target,
        NS + "animateTransform",
        attributeName="transform",
        type="translate",
        dur="2s",
        values=f"0 0;{dx} {dy}",
        fill="freeze",
    )
    return serialize(root)


def motion(page, row):
    raw = animated(Path(row["input"]).read_bytes(), row)
    optical = row["family"] == "eyewear"
    if optical:
        Path("samples/reflection.svg").write_bytes(raw)
    # Input is parsed XML from our fixture set. Only the fixed motion above is added.
    page.set_content("<style>body{margin:0}</style>" + raw.decode())
    page.evaluate('document.querySelector("svg").pauseAnimations()')
    region = (150, 108, 843, 195) if optical else (0, 0, 200, 200)
    frames = []
    for t in row["times"]:
        matrix = page.evaluate(
            """([id,t]) => {
          const s=document.querySelector('svg'); s.setCurrentTime(t);
          const m=document.getElementById(id).getCTM(); return [m.e,m.f]
        }""",
            [row["target"], t],
        )
        if any(abs(v - t * delta / 2) > 0.05 for v, delta in zip(matrix, row["translation"])):
            raise ValueError("Wrong motion at " + str(t))
        png = page.locator("svg").screenshot(omit_background=True)
        image = Image.open(io.BytesIO(png)).convert("RGBA")
        if not frames:
            first = image
        count, outside = changed(first, image, region)
        if outside or (t and not count):
            raise ValueError("Unexpected frame change")
        frames.append(dict(t=t, translation=matrix, changed=count, outside=outside))
        if optical:
            Path(f"work/reflection-{t}.png").write_bytes(png)
    return frames


def layout(row, raw):
    tree = parse(raw)
    if "lines" in row:
        lines = list(tree.iter(NS + "text"))
        if [x.text for x in lines] != row["lines"] or {x.get("x") for x in lines} != {"300"}:
            raise ValueError("Unicode or center mismatch")
        image = render(raw, (600, 200), trusted=True)
        if any(image.getpixel((x, 95))[3] for x in range(600)):
            raise ValueError("Line overlap")
    else:
        width, height = row["size"]
        source = parse(Path(row["input"]).read_bytes())
        source.attrib.update({"viewBox": f"0 0 {width} {height}", "height": str(height)})
        for name in ["eyewear", "wordmark"]:
            node(source, name).set("transform", f"translate(28 {height // 2 - 256})")
        if serialize(source) != raw:
            raise ValueError("Sign reflow changed protected content")
        image = render(raw, (width, height), trusted=True)
    x, y, right, bottom = image.getbbox()
    if not (0 < x < right < image.width and 0 < y < bottom < image.height):
        raise ValueError("Possible clipping")
    return image.getbbox()


def main():
    results = {}
    Path("work").mkdir(exist_ok=True)
    rows = [json.loads(s) for s in Path("samples/heldout.jsonl").read_text().splitlines()]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        context = browser.new_context(offline=True, service_workers="block")
        context.route("**/*", lambda route: route.abort())
        page = context.new_page()
        for row in rows:
            name = row["id"]
            if any(digest(row[k]) != h for k, h in row["sha256"].items()):
                raise ValueError("Fixture drift " + name)
            if row["task"] == "edit":
                before = Path(row["input"]).read_bytes()
                after = edit(row, before)
                if after != Path(row["expected"]).read_bytes():
                    raise ValueError("Changed protected XML " + name)
                if "colors" in row:
                    results[name] = check_tint(
                        before, after, row["target"], row["region"], row["colors"]
                    )
                else:
                    a, b = [render(s, (200, 200), trusted=True) for s in (before, after)]
                    count, outside = changed(a, b, row["region"])
                    if not count or outside:
                        raise ValueError("Invalid edit " + name)
                    results[name] = dict(changed=count, outside=outside)
            if row["task"] == "motion":
                results[name] = motion(page, row)
            if row["task"] == "layout":
                results[name] = layout(row, Path(row["expected"]).read_bytes())
        browser.close()
    for name in ["frames", "amber"]:
        render(Path("samples/" + name + ".svg").read_bytes(), (1024, 512)).save(
            "reports/" + name + ".png"
        )
    Path("reports/native.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(len(results), "deterministic edit, layout and motion checks completed")


if __name__ == "__main__":
    main()
