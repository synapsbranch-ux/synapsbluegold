# Adapter integrity test

This experiment checks a real backward pass, checkpoint and reload on the published OmniSVG 1.1 4B. It uses the single notched ticket for training and a different doorway for validation. Neither belongs to the 100-task manifest.

| Property | Observed result |
|---|---|
| Frozen base | 825 tensors loaded strictly from the pinned archive, BF16 CPU |
| Updates | 4 AdamW steps at 0.0001, one text sample per step, seed 42 |
| PEFT | Rank 16, alpha 32, dropout 0.05, 144 language attention projections |
| Parameters | 7,372,800 trainable in 288 LoRA tensors. No original embedding, vision or output parameters trainable |
| Loss on training example | 3.218655 → 2.960768 |
| Loss on validation example | 3.806845 → 3.809183 |
| Fit | 47.86 s in Trainer. 67.17 s including probes and save, excluding model load |
| Frozen output check | Disabling the adapter restored all 197,000 logits exactly at the first supervised position |
| Reload check | Fresh-process logits at the same position matched the saved adapted vector exactly |
| Exported adapter | 29,529,752 bytes of safetensors. SHA-256 `02c5676ab75185b7d72e302ccb53e33a1ae5f21396921237c190e4e5c480cd06` |

[Metadata and gradients](bluegold.json) · [Trainer record](trainer.json) · [Reload](reload.json)

The first export exhausted storage because the trainer included the frozen head and embedding matrices. Repeating the four steps with embedding serialization explicitly disabled produced the same SHA-256 for the LoRA tensors and a compact resumable checkpoint. We fixed the base identifier in adapter metadata to the pinned SVG checkpoint and rechecked reload. Checkpoints stay outside Git.

## Same-prompt truncation test

With one sequence, zero buffer and a 96-token cap, the frozen and adapted runs differed at three token positions. Both ran out of tokens before EOS. Upstream returned a partial black shape in each case, filling missing paint with its default. The stricter evaluator rejected both. Neither run proves an improvement in drawing quality. The adapter serves as an integration test only.

| Run | Sampled | Returned by CLI | Accepted | Generation seconds | Wall seconds |
|---|---:|---:|---:|---:|---:|
| [Base](../notch-base/run.json) | 1 | 1 | 0 | 99.66 | 109.99 |
| [Adapted](../notch-adapted/run.json) | 1 | 1 | 0 | 74.90 | 90.19 |

Both measurements shared CPU resources with other work. Do not read this timing difference as a throughput gain. For a quality comparison, increase the cap on both runs and evaluate independent examples. The training collator and official CLI also differ in instruction wording.
