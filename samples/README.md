# Test data

The SVG source here consists of original geometric fixtures written for this project. No private customer artwork, scraped SVGs, MMSVG records or external fonts are bundled. “Ralba Optical” is the text in the requested test. The drawing is a test illustration and does not assert any brand endorsement. Fonts are resolved locally. The captured runs used DejaVu Sans.

The 100 lines in `heldout.jsonl` are task instances. They share assets across related tasks. The images are white-backed 448 × 448 PNGs rendered from their expected documents. Use the input and prompt fields for inference. Keep the expected field out of the model input. Layout tests include both rendering existing type specimens and deterministic reflow. The motion cases apply two-second translations to an explicitly identified object. The original full frame, geometry-only diagnostic variant, tint pairs and signage variants all belong to one held-out family.

Each of the six smoke examples in `smoke.jsonl` has its own family. Four are eligible for training and two are validation examples. The default overfit diagnostic uses one of each. These are plumbing tests, with no statistical claims. Captions and checks were authored alongside the examples. There was no independent human review. New assets need their own origin, permission, caption review and near-duplicate check before being added.

`frames.svg` is the editable source. `amber.svg` and `mint.svg` each copy the shared paint server before changing one lens. `reflection.svg` uses a native SVG animation. To replay, open the raw SVG in an SVG-capable browser and reload. Some repository previewers suppress motion.
