"""Apply a local two-stop tint by explicit ID. Preserve the source and verify the edit."""

import argparse
import json
from pathlib import Path

from .svg import check_tint, parse, tint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--colors", nargs=2, required=True, metavar=("TOP", "BOTTOM"))
    parser.add_argument(
        "--box",
        type=int,
        nargs=4,
        required=True,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Authorized pixel box at 1024 by 512",
    )
    options = parser.parse_args()
    raw = options.source.read_bytes()
    view = parse(raw).get("viewBox", "").split()
    if view != ["0", "0", "1024", "512"]:
        parser.error("This edit check requires viewBox 0 0 1024 512")
    x, y, right, bottom = options.box
    if not (0 <= x < right <= 1024 and 0 <= y < bottom <= 512):
        parser.error("Expected a nonempty box inside the artwork")
    result = tint(raw, options.target, options.colors)
    metrics = check_tint(raw, result, options.target, tuple(options.box), options.colors)
    with options.output.open("xb") as output:
        output.write(result)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
