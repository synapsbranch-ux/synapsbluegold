# BlueGold · experiment log

14 December 2026 · CPU research run · no paid compute

## Representation fidelity

The starting question was whether an existing SVG checkpoint could preserve the ability to select one object after generation. The 4B codec round trip demonstrates a large gap between visual fidelity and editability. No model prediction was used in this test.

| Stage | Result |
|---|---|
| Original cases | 33 documents, including 6 disjoint training/validation fixtures |
| Preprocessing | 3 text-bearing inputs rejected by picosvg. A fourth file lost its gradient definition and failed reference validation. |
| Stock encoder → stock decoder | 0 of 29 nonblank, parseable renders. 25 were blank and four produced malformed geometry. |
| Same 4B payload with the documented offset correction | 29 of 29 rendered. No semantic IDs survived. |
| Mean absolute RGB error against the original | Median 1.351 of 255 across all 29, or 1.669 on the 23 held-out documents. White composite at 448 × 448. |
| Still problematic | Leaf 19.257, translucent fold 15.460, crescent 9.637. Most of these errors already appear in normalization. |

The 4B release itself emitted `196998, 151939, 151944, 151944` at the start of the ticket run. This matches the inference decoder's command and pixel origins. We correct training targets only. Do not apply the correction a second time to generated IDs. The 8B path needs an independent audit.

| Source | Normalized | Decoded with alignment |
|---|---|---|
| ![Case](codec/case/original.png) | ![Case normalized](codec/case/normalized.png) | ![Case decoded](codec/case/aligned.png) |
| ![Leaf](codec/leaf/original.png) | ![Leaf normalized](codec/leaf/normalized.png) | ![Leaf decoded](codec/leaf/aligned.png) |

[Raw round-trip measurements](codec/results.json) · [actual converted examples](codec/data/manifest.json) · [loader audit](loader.txt) · [upstream flags](cli-help.txt)

## Native SVG checks

All 20 edits, 15 layout checks and 15 motion checks passed on the original fixtures. These are deterministic test results. Most edit cases set one known group attribute. The two harder lens cases require separate gradients, protected subtrees and unchanged pixels outside a specified region. The left edit changed 64,530 pixels at 1024 × 512 and zero outside the authorized box on each of three backgrounds. The XML copy and reference checks also protect geometry inside that box.

The reflection group translated 0, 37.5, 75, 112.5 and 150 units at 0, 0.5, 1, 1.5 and 2 seconds respectively. Chromium screenshots showed zero changed pixels outside the reflection area. The layout checks include exact accented text, bounds checks and centered 1080 × 1820 and 1080 × 1920 versions. [Per-case evidence](native.json).

The test cases reuse related shapes. No separate blind reviewers tested these examples. Results cannot be interpreted as accuracy on 100 independent illustrations.

## Cost and scope

There was no GPU bill. CPU timings include local contention and should not be extrapolated to a GPU. No production acceptance rate, p95 latency or real cost per kept drawing can be inferred from this sample.

[Lambda single-GPU listings](https://lambda.com/instances) showed $1.09 per hour for an A6000 with 48 GB on 14 December 2026. A half-hour budget at that rate would be $0.545 in compute before tax, minimum billing, storage or transfers. Availability and the final invoice depend on the actual rental. This is a planning scenario only. For an illustrative 100 attempts at 20 GPU-seconds each and 50 accepted drawings, total compute is $0.606 or about $12.11 per thousand kept files. Doubling retries at fixed acceptance doubles cost. Measure the full batch time, including all sampled sequences.

The [published comparison](https://github.com/OpenVGLab/OmniSVG-train/tree/812489fd9d191e39fe94bc0c4027e5d0121e0fc6#4-inference) lists 17 GB for 4B and 26 GB for 8B, and 18.07 versus 20.11 seconds at 1,024 specialized tokens. Those are upstream numbers. Neither larger capacity nor a small adapter restores XML properties discarded by the representation. Defer 8B spending until a controlled comparison on static shape quality is justified.
