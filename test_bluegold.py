import json
import unittest
from collections import Counter
from pathlib import Path

from bg.cost import inference, summary, training
from bg.native import edit
from bg.sources import digest
from bg.svg import NS, check_tint, node, parse, render, tint


class SourceTests(unittest.TestCase):
    before = Path("samples/frames.svg").read_bytes()
    colors = ("#dc8c20", "#ffe2a6")

    def test_protected_content(self):
        after = tint(self.before)
        self.assertEqual(after, Path("samples/amber.svg").read_bytes())
        left, right = parse(self.before), parse(after)
        for name in ["glass", "lens-right", "wordmark", "reflections", "rims", "hinges", "bridge"]:
            from bg.svg import serialize

            self.assertEqual(serialize(node(left, name)), serialize(node(right, name)))
        self.assertNotEqual(
            node(right, "lens-left").get("fill"), node(right, "lens-right").get("fill")
        )
        checked = check_tint(self.before, after, "lens-left", (119, 77, 455, 340), self.colors)
        self.assertTrue(all(v["outside"] == 0 and v["changed"] > 0 for v in checked.values()))

    def test_negative_changes(self):
        after = tint(self.before)
        for modified in (
            self.before,
            after.replace(b"Ralba", b"RALBA"),
            after.replace(b"#92bedf", b"#eeeeee"),
            after.replace(b"1024", b"1014"),
        ):
            with self.assertRaises(ValueError):
                check_tint(self.before, modified, "lens-left", (119, 77, 455, 340), self.colors)
        with self.assertRaises(ValueError):
            tint(self.before, "missing")
        with self.assertRaises(ValueError):
            tint(after, "lens-left")

    def test_unsafe_and_blank(self):
        for content in (
            "<script/>",
            '<image href="data:image/png;base64,ab"/>',
            '<path fill="url(#missing)"/>',
            '<g id="a"/><g id="a"/>',
            '<rect fill="url(https://example.org)"/>',
            "<svg/>",
            '<g style="fill:blue"/>',
            '<path onload="x"/>',
            "<foreignObject/>",
            "<g><animateTransform/></g>",
            '<g xml:base="file:///"/>',
        ):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse(f'<svg xmlns="{NS[1:-1]}">{content}</svg>')
        for raw in (b"<!DOCTYPE svg><svg/>", b'<?xml-stylesheet href="x"?><svg/>', b"x" * 500001):
            with self.assertRaises(ValueError):
                parse(raw)
        with self.assertRaises(Exception):
            render(f'<svg xmlns="{NS[1:-1]}" viewBox="0 0 20 20"/>')

    def test_manifest_and_edits(self):
        def rows(name):
            return [
                json.loads(line) for line in Path(f"samples/{name}.jsonl").read_text().splitlines()
            ]

        held, smoke = rows("heldout"), rows("smoke")
        self.assertEqual(
            Counter(r["task"] for r in held), dict(text=25, image=25, edit=20, layout=15, motion=15)
        )
        self.assertEqual(len(set(r["id"] for r in held)), 100)
        seen = {}
        for row in held + smoke:
            for key in ["family"]:
                self.assertEqual(seen.setdefault(row[key], row["split"]), row["split"])
            if row["split"] == "held-out":
                for key, h in row["sha256"].items():
                    self.assertEqual(digest(row[key]), h)
                if row["task"] == "edit":
                    self.assertEqual(
                        edit(row, Path(row["input"]).read_bytes()),
                        Path(row["expected"]).read_bytes(),
                    )
            else:
                self.assertEqual(row["sha256"], digest(row["source"]))

    def test_invoice(self):
        self.assertEqual(inference(50, 0)["per_keep"], None)
        self.assertAlmostEqual(inference(2000, 50)["per_thousand"], 12.1111111, places=5)
        self.assertAlmostEqual(
            training(50000, 2048, 1, 2000, 1, 4.89)["cost"], 69.5466667, places=5
        )
        self.assertEqual(training(50, 100, 1, 100, 2, 1)["gpu_hours"], 100 / 3600)
        self.assertEqual(
            summary([dict(wall_s=n, sampled=5, returned=1) for n in range(1, 21)])["p95_s"], 19
        )
        with self.assertRaises(ValueError):
            inference(-1, 2)


if __name__ == "__main__":
    unittest.main()
