# logicshrink

Train neural-network weights so they synthesise into fewer logic gates once they are hardwired into silicon as constants.

> **Status: exploratory.** The toolchain works end to end. The main experiment (three GPT-2 MLP blocks, three seeds, four methods) is below. See [Limitations](#limitations) before citing any number.

## The idea

If a weight is a fixed integer baked into the circuit, there is no multiplier. `x * 6` is just `(x << 2) + (x << 1)`. Shifts are only wiring, so a constant multiplier costs about one adder per nonzero [canonical-signed-digit](https://en.wikipedia.org/wiki/Canonical_signed_digit) (CSD) digit of the weight, minus one. Zero is free, and ±1, ±2 and ±4 are free. 3, 5, 6 and 7 each cost one adder.

So in fixed-weight hardware, the cost of a layer depends on **which values its weights take**, not on how many bits they are stored in. Two effects matter:

1. **Digits per weight.** Fewer nonzero CSD digits means fewer adders.
2. **Shared sub-sums.** If several rows contain the same chunk of weights (up to sign) in the same columns, that partial sum is built once and reused.

This project adds a differentiable proxy for each effect to a quantisation-aware fine-tune. It then emits the trained weights as Verilog and counts real gates with Yosys + ABC.

## Results: GPT-2 small, three MLP blocks, three seeds

The MLPs of blocks 2, 6 and 10 (`c_fc` 768→3072 and `c_proj` 3072→768 each, 14M weights) are quantised and fine-tuned. The rest of the model stays fp32 and frozen. Each fine-tune is 1000 steps of distillation against the original model on C4 (lr 1e-3). Perplexity is measured on held-out C4 validation documents and on WikiText-2 test, which is a different domain. Gates are Yosys cell counts on 12 sampled 64×64 tiles per run, with the same tiles for every run. Every number is the mean over seeds 0, 1 and 2.

Four methods are compared, each swept along one knob:

- **Int4 + adder proxy (ours):** int4 fine-tune with λ × expected CSD digits per weight, λ ∈ {0, 0.3, 1, 3, 10, 30, 100}.
- **Allowed-value set** (the approach of Xu et al. 2024 and Armeniakos et al. 2023): weights restricted to 0 and the k cheapest ± constants by synthesised multiplier area ([`const_area_int8.json`](results/const_area_int8.json)). Run with int8 constants (k ∈ {7, 15, 31}) and with int4 constants (k ∈ {3, 5, 6}; k=3 is {0, ±1, ±2, ±4}, and k=7 is plain int4).
- **Int4 + magnitude pruning:** 30–85% of weights set to zero.
- **Ternary:** {−1, 0, +1} × scale, threshold swept.

![Gates per weight vs perplexity, 3 seeds](results/v2/gates_vs_ppl_seeds.png)

**Gates per weight at matched C4 perplexity** (mean ± sd over 3 seeds; from [`matched_ppl_c4.csv`](results/v2/matched_ppl_c4.csv)):

| Target C4 perplexity | Adder proxy (ours) | Pruning | Ternary | Allowed set, int4 | Allowed set, int8 |
|---|---|---|---|---|---|
| 37.01 | not reached | 40.3 (1 seed) | not reached | not reached | 68.2 ± 6.2 |
| 37.48 | **29.7 ± 0.6** | 33.0 ± 0.6 | not reached | 35.5 ± 1.2 | beyond sweep |
| 37.96 | **23.8 ± 0.4** | 29.1 ± 0.3 | not reached | beyond sweep | beyond sweep |
| 38.43 | **20.1 ± 0.5** | 26.1 ± 0.3 | not reached | beyond sweep | beyond sweep |
| 38.90 | **17.7 ± 0.3** | 23.1 ± 0.3 | 22.1 ± 0.8 | beyond sweep | beyond sweep |

"Beyond sweep" means the method's least accurate run is still more accurate than the target, so that point was not measured. The proxy's last point, λ=100, reaches 39.34 at 15.5 gates/weight; at about the same perplexity ternary needs about 18.3 and pruning about 20.5. For reference: fp32 scores 36.16 on C4, int4 rounding without training 37.59 at 44.1 gates/weight, and int4 fine-tuning 37.25 at 44.4. Per-run means and spreads: [`runs_mean_sd.csv`](results/v2/runs_mean_sd.csv).

**What it shows:**

- **The adder proxy needs the fewest gates at every accuracy it covers.** Compared with pruning it saves 10% at C4 perplexity 37.5, rising to 23% at 38.9. Compared with ternary it saves 20% at 38.9, and ternary cannot reach the higher-accuracy targets at all. Seed-to-seed spread is under 0.6 gates/weight and under 0.15 perplexity, so the gaps are well outside the noise.
- **It beats the allowed-value set at the same bit width.** With int4 constants, the allowed set's cheapest option (powers of two only) reaches 37.81 at 28.8 gates/weight; the proxy reaches that perplexity at about 25.3. The int8 allowed set is the most accurate method but costs at least 50 gates/weight, because int8 constants need wider adders.
- **The ordering holds on WikiText-2**, a different domain from the training data ([`matched_ppl.csv`](results/v2/matched_ppl.csv)), with larger error bars.
- **Fine-tuning on C4 makes WikiText perplexity worse for every method** (int4 rounding 49.6, int4 fine-tune 52.3, fp32 47.25). That is fine for comparing methods, but it shows the fine-tune moves the model toward its training data.
- **Only the extreme low end is untested.** Ternary at its loosest threshold (40.9, 10.8 gates/weight) and 85% pruning go further down the curve than any proxy run.

### First experiment (v1): one block, one seed

[`results/runs_s0`](results/runs_s0/summary.csv) has the earlier run: block 6 only, 200 steps on WikiText-2 train, evaluated on WikiText-2 test. There λ=10 needed 13% fewer gates than 50% pruning at matched perplexity and roughly tied ternary. Because train and test came from the same dataset, every fine-tuned run beat fp32. 4-wide sharing on ternary weights cut whole-matrix adders from 0.57 to 0.31 per weight ([`full_matrix_adders.csv`](results/runs_s0/full_matrix_adders.csv)); this is not yet synthesised. Reproduce with `./run_v1.sh`.

### Proxy calibration

Before training against a proxy, [`calibrate_proxy.py`](scripts/calibrate_proxy.py) checks that it tracks real synthesis. It does this on 120 random and structured 32×32 matrices ([`results/calibration`](results/calibration/summary.json)):

| Check | Spearman ρ |
|---|---|
| CSD digit count vs Yosys cells (no sharing) | 0.97 |
| Adder count with sharing vs Yosys cells with sharing | 0.98 |

Each adder costs about **50 cells**. On matrices built to share, sharing cut adders by 55% but cells by only 42%, because shared partial sums are wider.

## Limitations

- **Three seeds, three blocks, one model.** The seed spread is small, but this is still GPT-2 small, and only 3 of its 12 MLPs are quantised.
- **Range covered.** The comparison spans C4 perplexity 37.0–39.4 (fp32 is 36.2). Above about 39.4, only ternary and heavy pruning were run.
- **Gate count is not chip area.** No place-and-route was done, so wiring, fan-out of shared sums, timing (outputs are deep combinational adder trees with no pipelining) and power are all unmeasured.
- **Light logic optimisation.** ABC runs a plain `strash; map`. Its default optimisation script took more than 30 minutes per 32×32 tile. The counts are good for comparing runs but are not the best achievable.
- **Tiles, not the model.** Synthesis covers sampled 64×64 tiles. Sharing within a tile is limited by its 64 rows.
- **No comparison with ordinary hardware.** Every design here is a fixed-weight circuit. Whether any of them beats a small multiply-accumulate engine reading weights from SRAM is not tested.
- **The model doesn't fit the use case.** One GPT-2 block is about 4.7M weights, roughly 130M gates at these rates. Fixed-weight logic is far more practical for small edge models (wake word, activity, gesture) with about 10⁴–10⁶ weights.

## Next steps

1. Synthesise ternary with 4-wide sharing, and combine it with the adder proxy.
2. Switch to an edge-sized model (e.g. keyword spotting) and synthesise the whole model.
3. Run place-and-route on real PDKs (OpenLane + SkyWater 130) for area, timing and power. Compare against an SRAM + MAC baseline.

## Setup (macOS)

```bash
brew install yosys
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

Training uses Apple-silicon GPUs (MPS) or CUDA when available.

## Reproduce

```bash
./run_all.sh                          # v2: seeds 0 1 2, 1000 steps -> runs_v2_s*/, results/runs_v2_s*/, results/v2/
SEEDS="0" STEPS=200 ./run_all.sh      # quicker single-seed pass
./run_v1.sh                           # v1: block 6, WikiText, one seed -> runs_s0/
```

The full v2 batch takes about 11 hours on an M5 Pro. Datasets are downloaded and tokenised once into `.cache/`. The constant-multiplier areas for the allowed-value set come from `python -m logicshrink.constcost` (run automatically if missing).

Finished runs are skipped, so the script can be re-run after an interruption. Step by step:

| Step | Command | Output |
|---|---|---|
| 0. Calibrate the proxy against Yosys | `python scripts/calibrate_proxy.py` | `results/calibration/` |
| 1. Quantise / fine-tune blocks | `python scripts/train_layer.py --name proxy_int4 --layers 2,6,10 --bits 4 --lam 3` | `runs_s0/<name>/weights.npz`, `metrics.json` |
| 2. Emit + synthesise sampled tiles | `python scripts/synth_tiles.py runs_s0/*` | `runs_s0/<name>/synth.json` |
| 3. Table + plot | `python scripts/report.py runs_s0/* --out results/runs_s0` | `summary.csv`, `gates_vs_ppl.png` |
| 4. Combine seeds, matched perplexity | `python scripts/aggregate.py runs_v2_s* --out results/v2` | `matched_ppl_c4.csv`, `gates_vs_ppl_seeds.png` |
| 5. Whole-matrix adder counts | `python scripts/full_adders.py runs_s0/* --out results/runs_s0/full_matrix_adders.csv` | adders at chunk 8 and 4 |

**Do step 0 first.** If either rank correlation falls below 0.9, the script warns you, and training would optimise the wrong thing.

## Code

- [`logicshrink/csd.py`](logicshrink/csd.py): CSD digits, vectorised digit-cost lookup, and training-free CSD-aware rounding.
- [`logicshrink/proxy.py`](logicshrink/proxy.py) (torch):
  - `FakeQuantLinear`: straight-through fake quantisation, with per-row scales, ternary or intN, and an optional pruning mask.
  - `adder_proxy`: expected CSD digits per weight under a soft (softmax) assignment to integer levels, so it is differentiable.
  - `ChunkCodebook`: a VQ-style loss that pulls k-wide row chunks toward shared integer patterns. Each column block has its own codebook, because hardware can only share a sum between rows that read the same inputs.
- [`logicshrink/tile.py`](logicshrink/tile.py): converts an integer tile to an adder-graph IR, with optional chunk sharing, and emits it as Verilog (`assign y3 = x0 - (x2 <<< 1) + p7 ...`). The tests re-evaluate the emitted Verilog and check it equals `W @ x` exactly.
- [`logicshrink/constcost.py`](logicshrink/constcost.py): synthesised area of `x * c` for every int8 constant, used to pick the allowed-value set.
- [`logicshrink/synth.py`](logicshrink/synth.py): `synth -flatten -noabc; abc -g <simple gates> -script +strash;map; stat`, plus a parser for the cell count.

## Related work

The individual pieces all exist; the combination does not appear to (based on a targeted search, not a full review).

**Hardware-aware training for hardwired networks (closest in method).**
- Xu, Zhang, Schlichtmann & Li, [*Logic Design of Neural Networks for High-Throughput and Low-Power Applications*](https://arxiv.org/abs/2309.10510), ASP-DAC 2024. Embeds fixed weights in ASIC logic. Training forces weights onto the 40–120 values with the smallest synthesised multiplier area (Design Compiler, 45 nm). Small MLPs only.
- Armeniakos et al., [*Co-Design of Approximate Multilayer Perceptron for Ultra-Resource Constrained Printed Circuits*](https://arxiv.org/abs/2302.14576), IEEE TC 2023. Bespoke printed MLPs, retrained onto coefficients clustered by synthesised multiplier area. Reports 6× lower area at <1% accuracy loss. Tiny MLPs (≤130 MACs). Related: [cross-approximation](https://arxiv.org/abs/2303.08255) and [neural minimisation](https://arxiv.org/abs/2301.11142) of printed MLPs.

Both use a fixed set of allowed values from a synthesised-area lookup. Neither uses a differentiable CSD/adder cost, trains for shared partial sums, or goes beyond small MLPs.

**Hardwired LLMs (closest in target).**
- Fang Li, [*The Immutable Tensor Architecture*](https://arxiv.org/abs/2511.22889), 2025. Hardwires TinyLlama/Llama-2 weights as CSD shift-add constant multipliers. It estimates 4.85× fewer gates per MAC in theory (1.62× with routing). Training is unchanged, the ASIC numbers are mostly analytical, and no accuracy is measured.

**CSD and multiplierless realisation.**
- Constant multiplication with shared subexpressions is long-standing in DSP filter design (e.g. Voronenko & Püschel's Hcub). It has been applied after training to tune integer network weights for fewer adders ([Aksoy et al.](https://arxiv.org/abs/2108.02073)).
- [CAxCNN](https://www.researchgate.net/publication/342823253_CAxCNN_Towards_the_Use_of_Canonic_Sign_Digit_Based_Approximation_for_Hardware-Friendly_Convolutional_Neural_Networks) applies CSD approximation to pretrained CNNs.
- A [patent](https://patents.google.com/patent/US20190303756A1/en) covers reducing nonzero signed digits during training.
- Power-of-two quantisation (INQ, APoT) trains weights toward shift-friendly values for general-purpose hardware.
- hls4ml and LogicNets synthesise small fixed-weight networks onto FPGAs.

**What this project adds:**
1. a differentiable expected-CSD-digit loss, instead of a restricted value set
2. a sharing loss tied to the column blocks the hardware can actually share
3. both applied to a transformer layer, checked against real synthesis

The restricted-value-set training from the first two papers is included as a baseline, at both int8 and int4.

## License

MIT. See [LICENSE](LICENSE).
