"""A narrow, fail-closed SVG subset for the benchmark. No links, styles or scripts."""

import copy
import io
import re
import subprocess
import sys

from lxml import etree as ET
from PIL import Image, ImageChops

NS = "{http://www.w3.org/2000/svg}"
TAGS = set(
    "svg title desc defs g path rect circle ellipse line polyline polygon text tspan linearGradient stop".split()
)
ATTR = set(
    """id width height viewBox x y x1 y1 x2 y2 cx cy r rx ry d points fill stroke
stroke-width stroke-miterlimit stroke-linecap stroke-linejoin stroke-opacity stroke-dasharray
fill-opacity filling fill-rule opacity transform offset stop-color stop-opacity gradientUnits
font-family font-size font-weight text-anchor letter-spacing preserveAspectRatio""".split()
)
LOCAL = re.compile(r"url\(#([A-Za-z_][\w.-]*)\)")
COLORS = re.compile(r"#[\da-fA-F]{3,8}|[A-Za-z]+|rgba?\([\d., %]+\)")


def parse(raw):
    if isinstance(raw, str):
        raw = raw.encode()
    if len(raw) > 500_000 or b"<!" in raw or b"<?" in raw or b"\0" in raw:
        raise ValueError("Unsupported XML or size")
    root = ET.fromstring(raw, ET.XMLParser(resolve_entities=False, no_network=True, load_dtd=False))
    if root.tag != NS + "svg":
        raise ValueError("Expected namespaced SVG")
    ids, refs = {}, []
    for count, e in enumerate(root.iter(), 1):
        if count > 1500 or e.tag not in {NS + t for t in TAGS} or len(list(e.iterancestors())) > 24:
            raise ValueError(f"Unsupported element or complexity: {e.tag}")
        if e is not root and e.tag == NS + "svg":
            raise ValueError("Nested root")
        for key, val in e.attrib.items():
            if key not in ATTR or "\\" in val or ":" in val or "/" in val:
                raise ValueError(f"Unsupported attribute {key}")
            if key == "id":
                if val in ids or not re.fullmatch(r"[A-Za-z_][\w.-]*", val):
                    raise ValueError("Invalid or duplicate ID")
                ids[val] = e.tag
            ref = LOCAL.fullmatch(val)
            if ref and key in {"fill", "stroke"}:
                refs.append(ref[1])
            elif "url" in val.lower() or (
                key in {"fill", "stroke", "stop-color"} and not COLORS.fullmatch(val)
            ):
                raise ValueError("Forbidden paint or reference")
    if any(ids.get(ref) != NS + "linearGradient" for ref in refs):
        raise ValueError("Unresolved gradient")
    return root


def serialize(root):
    return ET.tostring(root, encoding="utf-8")


def node(root, name):
    found = root.xpath("//*[@id=$id]", id=name)
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {name}")
    return found[0]


def tint(raw, target="lens-left", colors=("#dc8c20", "#ffe2a6")):
    root = parse(raw)
    lens = node(root, target)
    match = LOCAL.fullmatch(lens.get("fill", ""))
    if not match or any(not re.fullmatch("#[a-fA-F0-9]{6}", c) for c in colors):
        raise ValueError("A local two-stop gradient and solid hex colors are required")
    gradient = node(root, match[1])
    clone = copy.deepcopy(gradient)
    new_id = target + "-paint"
    clone.set("id", new_id)
    for stop, color in zip(clone.findall(NS + "stop"), colors, strict=True):
        stop.set("stop-color", color)
    gradient.addnext(clone)
    lens.set("fill", f"url(#{new_id})")
    result = serialize(root)
    parse(result)
    return result


def render(raw, size=(448, 448), *, trusted=False):
    clean = serialize(parse(raw))
    if not all(1 <= x <= 2048 for x in size):
        raise ValueError("Invalid dimensions")
    if trusted:
        import cairosvg

        data = cairosvg.svg2png(bytestring=clean, output_width=size[0], output_height=size[1])
    else:
        proc = subprocess.run(
            [sys.executable, "-m", "bg.svg", *map(str, size)],
            input=clean,
            capture_output=True,
            check=True,
            timeout=10,
        )
        data = proc.stdout
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    if image.getbbox() is None:
        raise ValueError("Blank output")
    return image


def background(image, color):
    base = Image.new("RGBA", image.size, color)
    return Image.alpha_composite(base, image).convert("RGB")


def changed(a, b, box):
    diff = ImageChops.difference(a, b)
    bands = diff.split()
    mask = bands[0]
    for band in bands[1:]:
        mask = ImageChops.lighter(mask, band)
    total = sum(mask.histogram()[1:])
    mask.paste(0, box)
    return total, sum(mask.histogram()[1:])


def check_tint(before, after, target, region, colors):
    # Require the complete expected tree (including the untouched shared definition).
    expected = parse(tint(before, target, colors))
    if ET.tostring(parse(after), method="c14n") != ET.tostring(expected, method="c14n"):
        raise ValueError("Unexpected structure, text, paint or protected change")
    a, b = (render(raw, (1024, 512), trusted=True) for raw in (before, after))
    result = {}
    for color in ("transparent", "#ffffff", "#151c25"):
        x, y = (a, b) if color == "transparent" else (background(a, color), background(b, color))
        total, outside = changed(x, y, region)
        if not total or outside:
            raise ValueError("Missing change or pixels outside authorized region")
        result[color] = {"changed": total, "outside": outside}
    return result


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    render(sys.stdin.buffer.read(), tuple(map(int, sys.argv[1:])), trusted=True).save(
        sys.stdout.buffer, "PNG"
    )
