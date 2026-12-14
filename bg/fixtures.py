"""Build the fixed synthetic evaluation and disjoint smoke samples from original XML."""

import json
from pathlib import Path

from .sources import digest
from .svg import NS, background, node, parse, render, serialize, tint

S = Path("samples")
E = S / "eval"
M = S / "smoke"
# Explicit geometric references. Related tasks stay in one family, always in evaluation.
SHAPES = [
    (
        "case",
        "A blue eyeglass case with rounded corners, a dark seam and a golden latch.",
        '<rect x="14" y="54" width="172" height="92" rx="29"/><rect x="14" y="96" width="172" height="8" fill="#172d47"/><rect x="85" y="87" width="30" height="26" rx="7" fill="#ffb633"/>',
    ),
    (
        "drop",
        "A blue teardrop with a curved white glint.",
        '<path d="M100 14 Q34 94 41 127 C53 205 161 197 161 118 Q161 88 100 14Z"/><path d="M66 123 Q68 144 92 149" fill="none" stroke="white" stroke-width="9"/>',
    ),
    (
        "disc",
        "A blue record with a circular transparent hole and a golden center ring.",
        '<path fill-rule="evenodd" d="M100 20A80 80 0 1 1 99.9 20Z M100 86A14 14 0 1 0 100.1 86Z"/><circle cx="100" cy="100" r="32" fill="none" stroke="#ffc755" stroke-width="14"/>',
    ),
    (
        "switch",
        "A network switch above three servers labeled A, B and C. Connect all three.",
        '<path d="M100 52V127 M40 127V90H160V127" fill="none" stroke="#132342" stroke-width="5"/><rect x="55" y="20" width="90" height="35" rx="8"/>'
        + "".join(
            f'<rect x="{x - 26}" y="124" width="52" height="50" rx="6"/><text x="{x}" y="157" text-anchor="middle" font-size="23" fill="#ffffff">{letter}</text>'
            for x, letter in zip([40, 100, 160], "ABC")
        ),
    ),
    (
        "bottle",
        "A blue pump bottle with a gold label and a navy dispensing nozzle.",
        '<rect x="52" y="64" width="96" height="116" rx="19"/><path d="M85 64V28H65V16H145V28H115V64Z" fill="#193449"/><rect x="66" y="92" width="68" height="49" fill="#ffbc40"/>',
    ),
    (
        "envelope",
        "A blue envelope with a white V-shaped fold.",
        '<rect x="16" y="44" width="168" height="112" rx="12"/><path d="M20 51L100 113L180 51" stroke="white" stroke-width="7" fill="none"/>',
    ),
    (
        "bus",
        "A blue bus with two black wheels and two white windows.",
        '<rect x="16" y="43" width="168" height="100" rx="18"/><path d="M31 59H92V97H31Z M104 59H167V97H104Z" fill="white"/><circle cx="52" cy="145" r="17" fill="#202337"/><circle cx="148" cy="145" r="17" fill="#202337"/>',
    ),
    (
        "star",
        "A symmetric five-point blue star.",
        '<polygon points="100,11 123,68 186,73 138,115 153,179 100,145 47,179 62,115 14,73 77,68"/>',
    ),
    (
        "moon",
        "A blue crescent moon open to the right.",
        '<path d="M134 19C-5 3 -5 197 134 181Q20 100 134 19Z"/>',
    ),
    (
        "watch",
        "An analog watch with a blue strap and white dial showing three o’clock.",
        '<rect x="68" y="10" width="64" height="180" rx="17"/><circle cx="100" cy="100" r="53" fill="white" stroke="#183351" stroke-width="9"/><path d="M100 61V100H127" stroke="#183351" stroke-width="7" fill="none"/>',
    ),
    (
        "book",
        "A blue open book in two halves with a narrow transparent gutter.",
        '<path d="M18 40Q58 28 96 50V165Q58 143 18 155Z M182 40Q142 28 104 50V165Q142 143 182 155Z"/>',
    ),
    (
        "kite",
        "A blue kite with a curved orange tail.",
        '<path d="M100 12L162 66L100 145L38 66Z"/><path d="M100 145Q67 164 125 188" stroke="#ed7c26" fill="none" stroke-width="6"/>',
    ),
    (
        "cloud",
        "A blue cloud with three rounded lobes.",
        '<path d="M45 148C-3 148 7 80 49 84C53 23 143 23 148 88C192 80 200 148 151 148Z"/>',
    ),
    (
        "key",
        "A blue key pointing to the right with a transparent circular hole.",
        '<path fill-rule="evenodd" d="M93 87H185V125H161V111H93A44 44 0 1 1 93 87Z M37 100A13 13 0 1 0 63 100A13 13 0 1 0 37 100Z"/>',
    ),
    (
        "cup",
        "Blue coffee mug with a ring handle and a separate dark saucer.",
        '<circle cx="146" cy="95" r="28" stroke="#2879bd" stroke-width="14" fill="none"/><path d="M28 49H143V125Q143 149 112 149H59Q28 149 28 125Z"/><rect x="22" y="157" width="142" height="9" fill="#1f3551"/>',
    ),
    (
        "pin",
        "A blue map pin with a white circular center.",
        '<path d="M100 191Q39 114 39 77A61 61 0 0 1 161 77Q161 114 100 191Z"/><circle cx="100" cy="77" r="25" fill="white"/>',
    ),
    (
        "flag",
        "Waving blue flag on a dark vertical pole.",
        '<rect x="30" y="20" width="9" height="163" fill="#112233"/><path d="M39 33C72 8 126 63 166 33V103C126 133 72 78 39 103Z"/>',
    ),
    (
        "pyramid",
        "Three blue triangular mountain peaks with a golden sun.",
        '<circle cx="145" cy="49" r="26" fill="#ffbc40"/><path d="M8 159L53 87L74 118L104 53L134 111L149 87L192 159Z"/>',
    ),
    (
        "bar",
        "Three ascending blue bars with equal gaps.",
        '<path d="M24 114H62V174H24Z M81 70H119V174H81Z M138 26H176V174H138Z"/>',
    ),
    (
        "leaf",
        "A single tilted blue leaf with a white diagonal vein.",
        '<path d="M36 164Q-1 35 167 27Q184 177 36 164Z"/><path d="M36 164L140 58" stroke="white" stroke-width="6"/>',
    ),
    (
        "badge",
        "Blue octagonal badge with a white check mark.",
        '<path d="M68 20H132L180 68V132L132 180H68L20 132V68Z"/><path d="M54 100L88 133L145 68" fill="none" stroke="white" stroke-width="13"/>',
    ),
    (
        "fold",
        "A tilted blue square with a translucent gold overlay.",
        '<rect transform="rotate(15 100 100)" x="39" y="39" width="122" height="122"/><circle fill="#ffbc40" opacity=".5" cx="124" cy="119" r="55"/>',
    ),
    (
        "sunrise",
        "Half a blue sun rising above three thin horizontal lines.",
        '<path d="M31 100A69 69 0 0 1 169 100Z M15 108H185V114H15Z M32 123H168V129H32Z M52 138H148V144H52Z"/>',
    ),
    (
        "ribbon",
        "Two interlocking angular blue ribbons with a lighter right side.",
        '<path d="M20 51H88L131 151H63Z"/><path d="M180 51H112L69 151H137Z" fill="#54bfe1" fill-opacity=".8"/>',
    ),
]
SMOKE = [
    (
        "notch",
        "A blue notched ticket.",
        '<path d="M22 47H178V85L161 100L178 115V153H22V115L39 100L22 85Z"/>',
    ),
    ("bolt", "A blue lightning bolt.", '<path d="M103 13L35 116H86L70 187L166 76H110L140 13Z"/>'),
    ("hourglass", "A blue hourglass.", '<path d="M39 24H161L100 100L161 176H39L100 100Z"/>'),
    ("plus", "A blue plus sign.", '<path d="M75 25H125V75H175V125H125V175H75V125H25V75H75Z"/>'),
    (
        "gate",
        "A blue doorway with an open bottom.",
        '<path d="M29 175V28H171V175H137V62H63V175Z"/>',
    ),
    ("stair", "A blue three-step staircase.", '<path d="M22 178V126H74V74H126V22H178V178Z"/>'),
]


def icon(body):
    return (
        f'<svg xmlns="{NS[1:-1]}" width="200" height="200" viewBox="0 0 200 200">'
        f'<g id="object" fill="#2879bd">{body}</g></svg>'
    ).encode()


def save(path, raw):
    parse(raw)
    path.write_bytes(raw)
    return str(path)


def build():
    for p in (E, M, S / "pairs", S / "image", S / "layout"):
        p.mkdir(parents=True, exist_ok=True)
    rows, smoke = [], []
    frames = (S / "frames.svg").read_bytes()
    geometry = parse(frames)
    geometry.remove(node(geometry, "wordmark"))
    save(E / "eyewear.svg", serialize(geometry))
    for i, (name, caption, body) in enumerate(SMOKE):
        source = save(M / (name + ".svg"), icon(body))
        smoke.append(
            dict(
                id=name,
                family=name,
                prompt=caption,
                source=source,
                split="train" if i < 4 else "val",
                sha256=digest(source),
            )
        )
    for i, (name, prompt, body) in enumerate(
        [("eyewear", (S / "eyewear.txt").read_text().strip(), None), *SHAPES]
    ):
        path = E / (name + ".svg")
        if body:
            save(path, icon(body))
        source = "samples/frames.svg" if i == 0 else str(path)
        image = S / "image" / (name + ".png")
        background(render(Path(source).read_bytes(), trusted=True), "white").save(image)
        rows.append(
            dict(id="text-" + name, task="text", family=name, prompt=prompt, expected=source)
        )
        rows.append(
            dict(
                id="image-" + name,
                task="image",
                family=name,
                input=str(image),
                expected=source,
                prompt="Vectorize the reference, preserving the silhouette, negative space and colors.",
            )
        )
        if i == 0:
            for side, colors, label, x in [
                ("left", ("#dc8c20", "#ffe2a6"), "amber", 119),
                ("right", ("#379580", "#bef0d3"), "mint", 569),
            ]:
                target = "lens-" + side
                after = save(
                    S / ("amber.svg" if side == "left" else "mint.svg"),
                    tint(frames, target, colors),
                )
                rows.append(
                    dict(
                        id="edit-" + side,
                        task="edit",
                        family=name,
                        input=source,
                        expected=after,
                        target=target,
                        colors=colors,
                        region=[x, 77, x + 336, 340],
                        protected=[
                            e.get("id")
                            for e in parse(frames).iter()
                            if e.get("id") and e.get("id") not in (target, "lenses", "eyewear")
                        ],
                        prompt=f"Change only the {side} lens tint to {label}. Preserve all other artwork.",
                    )
                )
        elif i <= 18:
            tree = parse(path.read_bytes())
            color = ["#ba4c5b", "#18644b", "#7333cb"][i % 3]
            node(tree, "object").set("fill", color)
            after = save(S / "pairs" / (name + ".svg"), serialize(tree))
            rows.append(
                dict(
                    id="edit-" + name,
                    task="edit",
                    family=name,
                    input=source,
                    expected=after,
                    target="object",
                    color=color,
                    protected=["all descendants"],
                    region=[0, 0, 200, 200],
                    prompt=f"Set only the fill attribute of the group object to {color}. Keep child overrides.",
                )
            )
        if i < 15:
            target = "reflections" if not i else "object"
            end = [150, 0] if not i else ([8, 0] if i % 2 else [0, 7])
            rows.append(
                dict(
                    id="motion-" + name,
                    task="motion",
                    family=name,
                    input=source,
                    target=target,
                    translation=end,
                    times=[0, 0.5, 1, 1.5, 2],
                    prompt=f"Move {target} by {end} over two seconds, linearly. Keep all other nodes fixed.",
                )
            )
    labels = [
        ("Été à Port-au-Prince", "Kreyòl"),
        ("Optique", "Lunettes"),
        ("Lè ouvèti", "Lendi"),
        ("Carte", "Accès"),
        ("Nouveau", "Découvrir"),
        ("Café", "Crème"),
        ("Commande", "Reçue"),
        ("Prêt", "À retirer"),
        ("Ouvè", "Jodi a"),
        ("Öffnen", "Größe"),
        ("Año", "Visión"),
        ("Montréal", "Noël"),
        ("São Paulo", "Ação"),
    ]
    for i, (a, b) in enumerate(labels):
        name = f"label-{i + 1:02d}"
        path = save(
            S / "layout" / (name + ".svg"),
            (
                f'<svg xmlns="{NS[1:-1]}" viewBox="0 0 600 200" width="600" height="200">'
                f'<g fill="#1b3771" font-family="DejaVu Sans" text-anchor="middle" font-size="42">'
                f'<text id="line1" x="300" y="79">{a}</text><text id="line2" x="300" y="143">{b}</text></g></svg>'
            ).encode(),
        )
        rows.append(
            dict(
                id=name,
                task="layout",
                family="typesetting",
                expected=path,
                lines=[a, b],
                prompt=f"Set “{a}” and “{b}” on two centered editable lines on a 600 by 200 canvas.",
            )
        )
    for h in (1600, 1820, 1920):
        tree = parse(frames)
        tree.set("viewBox", f"0 0 1080 {h}")
        tree.set("width", "1080")
        tree.set("height", str(h))
        for el in [node(tree, "eyewear"), node(tree, "wordmark")]:
            el.set("transform", f"translate(28 {h // 2 - 256})")
        path = save(S / "layout" / f"sign-{h}.svg", serialize(tree))
        if h > 1600:
            rows.append(
                dict(
                    id=f"sign-{h}",
                    task="layout",
                    family="eyewear",
                    input="samples/layout/sign-1600.svg",
                    expected=path,
                    size=[1080, h],
                    prompt=f"Recenter the promotion on 1080 × {h}. Preserve proportions.",
                )
            )
    for row in rows:
        row["split"] = "held-out"
        row["sha256"] = {key: digest(row[key]) for key in ("input", "expected") if key in row}
    for name, items in [("heldout", rows), ("smoke", smoke)]:
        (S / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
        )


if __name__ == "__main__":
    build()
