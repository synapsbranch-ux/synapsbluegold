# Synaps BlueGold

A local research project for generating vector artwork with pretrained weights and editing existing SVG by ID. Start with the [measured results](reports/RESULTS.md), [source audit](SOURCES.md) and [100-case evaluation manifest](samples/heldout.jsonl).

| Editable source | Left lens changed to amber |
|---|---|
| [![Original](reports/frames.png)](samples/frames.svg) | [![Amber edit](reports/amber.png)](samples/amber.svg) |

These two previews show the hand-authored XML fixture and a deterministic edit. Both lenses initially share a gradient. The edit copies it, changes two stops and redirects just one lens. See the [source](samples/frames.svg), [edited code](samples/amber.svg) and [two-second reflection animation](samples/reflection.svg). The animation uses an existing SVG transform on the highlight group. Neural outputs are in the results section.

## Setup

Use Linux, Python 3.12, Git, curl, libcairo2 and DejaVu Sans. Run commands from the repository root. For NVIDIA hardware, substitute the matching PyTorch 2.6.0 / torchvision 0.21.0 CUDA wheels. The default work directory is disposable. Set `BLUEGOLD_HOME` to an absolute directory to keep external code and models elsewhere.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-star.txt
python -m playwright install chromium --only-shell
export OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
python -m unittest -v
python -m bg.native
python -m bg.edit samples/frames.svg work/amber.svg --target lens-left --colors '#dc8c20' '#ffe2a6' --box 119 77 455 340
cmp samples/amber.svg work/amber.svg
```

For an existing Chromium build, set `CHROMIUM` to its executable path. The native check uses an offline browser context and a restricted SVG profile. To regenerate the bundled synthetic data from the fixture definitions, run `python -m bg.fixtures` before testing. Only do this when intentionally rebuilding the fixed test set.

## Check the representation first

```bash
python -m bg.sources code
python -m bg.roundtrip
python -m bg.sources vl3
HF_HUB_OFFLINE=1 python -m bg.adapt check
```

The round trip needs no model. Inspect `work/codec/results.json`, original PNGs, normalized SVGs, unmodified token lists and decoded previews. Expected rejections include unsupported text. Only the smoke families are exported to `work/codec/data`. The loader verifies the actual payload length, supervised tokens, padding and image alignment. [Source notes](SOURCES.md) explain the 4B alignment test, the separate 8B special-token issue and licensing caveats.

## Reproduce inference

The following commands download a 7.69 GB SVG checkpoint plus the processor assets. The wrapper executes the official CLI main function with an in-memory loader replacement. It requires one prompt or one image per invocation and a new output directory. It records all rows before filtering. An unbuffered run uses `--buffer 0`. With upstream defaults a request for one generates five sequences.

```bash
python -m bg.sources vl3 4B
mkdir -p work/product
cp samples/image/case.png work/product/
export HF_HUB_OFFLINE=1
python -m bg.baseline --model-size 4B --task text-to-svg --input samples/eyewear.txt --output work/text --num-candidates 1 --save-all-candidates --save-png --verbose
python -m bg.evaluate work/text
python -m bg.baseline --model-size 4B --task image-to-svg --input work/product --output work/image --num-candidates 1 --max-length 512 --save-all-candidates --save-png --verbose
python -m bg.evaluate work/image --reference samples/image/case.png
```

Keep the log even if the upstream filter returns nothing. Evaluate the raw token rows whenever present. The evaluator rejects incomplete sequences, unresolved paint, blank output and invalid or unsafe SVG. For references it reports silhouette intersection over union and white-background RGB mean absolute error at 448 pixels. Ranking by lower error is a diagnostic. It cannot establish user acceptance. The original XML document always remains the master for text, layer identity and edits.

For 8B, download `python -m bg.sources vl7 8B` on a machine with enough storage and memory, then rerun the two commands with `--model-size 8B` and fresh output paths. A 17.23 GB checkpoint and runtime overhead require more memory than the CPU environment used here.

### StarVector 1B

The comparator accepts an image only. Its 5.14 GB release includes the StarCoder weights and tokenizer. It uses the published StarVector encoder, projection, generation and stopping logic. The loader binds the published tensors to the matching Transformers GPTBigCode architecture and checks every key. It uses BF16, one greedy sequence and a separate XML token budget.

```bash
python -m bg.sources star
python -m bg.star samples/image/case.png work/star --max-length 1536
python -m bg.evaluate work/star --reference samples/image/case.png
```

## Verify a small adapter

This test intentionally overfits one original geometric example. The 96-token cap tests truncation handling. Compare completeness before comparing artwork. The pinned 4B release, processor, upstream training loader and verified data export above are required.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m bg.baseline --model-size 4B --task text-to-svg --input samples/notch.txt --output work/notch-base --num-candidates 1 --max-length 96 --buffer 0 --save-all-candidates --save-png --verbose
python -m bg.adapt fit --steps 4
python -m bg.adapt reload
python -m bg.baseline --model-size 4B --task text-to-svg --input samples/notch.txt --output work/notch-adapted --num-candidates 1 --max-length 96 --buffer 0 --save-all-candidates --save-png --verbose --adapter work/lora/adapter
python -m bg.evaluate work/notch-base
python -m bg.evaluate work/notch-adapted
```

The adapter and its checksums go to `work/lora/adapter`. Trainer writes separate checkpoints under `work/lora/state`. For a further four steps use `python -m bg.adapt fit --steps 8 --resume work/lora/state/checkpoint-4` and rerun reload. Resume only from your own trusted training state. The script freezes the vision encoder, original embedding and output layers, inspects all language attention projections, checks gradients and optimizer membership, and compares fixed-input logits after a fresh load and with adapters disabled.

## Cost per accepted drawing

```bash
python -m bg.cost --gpu-seconds 2000 --accepted 50 --hourly 1.09
```

Supply total **billed** GPU seconds across all devices, failed attempts, reranking and idle periods. Include any additional dollar costs with `--extra`. The example is illustrative. A run with zero accepted drawings returns null for unit cost. No component provisions resources or submits a paid job.

### Optional native XML edit comparison

The official Qwen2.5-Coder 3B Q4_K_M release requires about 2.11 GB for the GGUF file. Its own ChatML tokenizer handles ordinary XML. It does not process OmniSVG token sequences.

```bash
python -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.32
python -m bg.sources coder-q4
python -m bg.coder
```

The comparison uses the existing frames and product-case sources. It preserves raw text in `work/coder` and checks the parsed output against protected content. The prompt specifies target colors and the gradient ID for the exact edit. Only validated static SVG reaches CairoSVG. No generated application code is executed.
