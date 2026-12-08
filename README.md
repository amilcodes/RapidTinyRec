# RapidTinyRec

Fast inference for [MiniOneRec](https://github.com/AkaliKong/MiniOneRec), an LLM-based generative recommender. One request takes 2.6 ms on an H100, down from 869 ms with Hugging Face `generate`.

![Latency vs HR@10 on the H100](research/figures/h100_latency_quality.png)

The repo has two parts:

- **`rapidtinyrec`**: the original beam-search stack. Validated FP32, rankings bit-identical to the baseline, 869 → 115 ms on an RTX A6000.
- **`rapidtinyrec/speedrun`**: a from-scratch engine that runs each request as one CUDA graph and replaces beam search with **certified exact decoding**.

## How certified decoding works

```mermaid
flowchart LR
    A[User history prompt] --> B["Forward 1<br/>prompt + every first-level trie node"]
    B --> C["Upper bound on every item<br/>(each term is a log-prob ≤ 0)"]
    C --> D["Keep only the prefixes<br/>that can still reach the top K"]
    D --> E["Forward 2, late entry<br/>rows join at layer 22–26 via a small bridge"]
    E --> F[Top K, proven globally optimal]
```

Two forwards are enough, and the certificate proves the returned top-K is the best under the model's own scores. Late entry makes the second forward cheap: new rows skip the early layers using a bridge distilled from the parent node's hidden state (no labels needed).

## Results

Office dataset, batch 1, FP16, median of 2×500 requests on one H100. HR@10 is over all 4,866 test users.

| Decoder | ms | users/s | HR@10 |
| :--- | ---: | ---: | ---: |
| Beam-50 (same engine) | 5.13 | 970 | 0.1681 |
| Certified exact | 4.21 | 1,301 | 0.1677 |
| Certified + late entry | **2.61** | **2,624** | 0.1687 |
| + SASRec term inside the search | 2.89 | – | **0.1825** |
| FlashRec, same GPU and prompts | 11.5 | 408–500 | 0.1644 |
| HF `generate`, FP32 (A6000) | 868.8 | – | 0.1589 |

- Checked against exhaustive scoring: every user's top-10 is certified, with differences only at FP16 near-ties.
- Most of the speedup comes from late entry. Certification alone is 1.2× faster than beam-50.
- Certified top-500 takes 6.1 ms vs 18.1 ms for MiniOneRec's beam-500.

The step-by-step A6000 ablations for the beam-search stack are in [docs/benchmarks.md](docs/benchmarks.md). The paper draft is [research/paper/main.pdf](research/paper/main.pdf).

## Quick start

Linux, Python 3.11+, CUDA.

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e .
python -m rapidtinyrec.prepare_release --release-root releases/office
```

Beam-search stack (FP32 default, add `--precision bf16-experimental` for BF16):

```bash
python -m rapidtinyrec.run folded \
  --release-root releases/office --reference-results GQA_RESULTS \
  --output-root results/folded-fp32
```

Speedrun engine, certified decoding with late entry:

```bash
python scripts/bench.py --release releases/office --out results/certified \
  --engine exacttrie --n-prefix 16 --n-expand 50 --fuse-first --template-cache \
  --dtype float16 --attn triton --tree-fast --compile default \
  --late-entry 22:bridge_e22_w.pt --modes latency,quality
```

Bridges are trained with `scripts/train_bridge.py` (about 2 minutes on one H100). All flags and configurations are in [SPEEDRUN.md](SPEEDRUN.md), and every ablation and profiler is in [docs/reproduce.md](docs/reproduce.md).

## Layout

```
rapidtinyrec/            beam-search stack: model runner, constraints, audits, CLI
rapidtinyrec/speedrun/   speedrun engine: certified decoding, bridges, Triton kernels
scripts/                 benchmarks, bridge training, analysis, figures, SLURM jobs
benchmarks/              pinned evidence: per-request timings, profiles, failed runs
research/                plan, paper, figures, results/
docs/                    method notes and one page per optimization
tests/                   unit tests (run in CI)
```

## License

Apache-2.0. Built on MiniOneRec; see [NOTICE](NOTICE).
