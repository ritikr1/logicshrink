# logicshrink

Train neural-network weights so they synthesise into fewer logic gates once they are hardwired into silicon as constants.

> **Status: exploratory.** The toolchain works end to end, and the first experiment (one GPT-2 MLP block, one seed) is below. The results are suggestive, not established. See [Limitations](#limitations) before citing any number.

## The idea

If a weight is a fixed integer baked into the circuit, there is no multiplier. `x * 6` is just `(x << 2) + (x << 1)`. Shifts are only wiring, so a constant multiplier costs about one adder per nonzero [canonical-signed-digit](https://en.wikipedia.org/wiki/Canonical_signed_digit) (CSD) digit of the weight, minus one. Zero is free, and ±1, ±2 and ±4 are free. 3, 5, 6 and 7 each cost one adder.

So in fixed-weight hardware, the cost of a layer depends on **which values its weights take**, not on how many bits they are stored in. Two effects matter:

1. **Digits per weight.** Fewer nonzero CSD digits means fewer adders.
2. **Shared sub-sums.** If several rows contain the same chunk of weights (up to sign) in the same columns, that partial sum is built once and reused.

This project adds a differentiable proxy for each effect to a quantisation-aware fine-tune. It then emits the trained weights as Verilog and counts real gates with Yosys + ABC.

## Results: GPT-2 small, block 6 MLP, seed 0

Only block 6's MLP (`c_fc` 768→3072 and `c_proj` 3072→768) is quantised and trained. The rest of the model stays fp32 and frozen. Each fine-tune runs 200 steps of distillation against the original model at lr 1e-3. Gates are Yosys cell counts on 6 sampled 64×64 tiles per run, with the same tile positions for every run.

![Gates per weight vs perplexity](results/runs_s0/gates_vs_ppl.png)

| Run | What it is | Perplexity | Gates / weight |
|---|---|---|---|
| `ptq_int4` | round to int4, no training | 48.06 | 44.8 |
| `csdround_int4` | round to the nearby level with fewer CSD digits, no training | 48.12 | 36.8 |
| `qat_int4` | int4 fine-tune (main baseline) | 45.13 | 44.8 |
| `proxy_int4_lam1` | + adder proxy, λ=1 | 45.24 | 38.4 |
| `proxy_int4_lam3` | + adder proxy, λ=3 | 45.52 | 32.9 |
| **`proxy_int4_lam10`** | + adder proxy, λ=10 | **45.96** | **27.6** |
| `qat_int4_prune50` | int4 fine-tune with 50% magnitude pruning | 45.99 | 31.8 |
| `qat_ternary` | ternary fine-tune | 46.15 | 26.2 |
| `proxy_cb30_k4` | + adder proxy + strong 4-wide sharing loss | 47.37 | 40.0 |

Full table, including all 18 runs: [`results/runs_s0/summary.csv`](results/runs_s0/summary.csv). The fp32 model scores 47.25. Every fine-tuned run beats it because of a test-set confound (see [Limitations](#limitations)), so compare runs with each other only.

**What it shows so far:**

- **The adder proxy gives a smooth trade-off between accuracy and gates.** Raising λ took gates from 44.8 to 27.6 per weight (−38%) for +0.8 perplexity.
- **At matched perplexity, it needs about 13% fewer gates than 50% pruning** (27.6 vs 31.8 at about 46.0). This is one seed, so treat it as a hypothesis.
- **It roughly ties ternary, but does not beat it.** Ternary uses 5% fewer gates at 0.19 worse perplexity, which is within likely noise.
- **The sharing loss did not produce useful 8-wide sharing.** At 4 wide it did create sharing (`proxy_cb30_k4`), but cost 2.2 perplexity.
- **Ternary weights share well at 4 wide without being trained to.** Counting adders over whole matrices in 256-row strips ([`full_matrix_adders.csv`](results/runs_s0/full_matrix_adders.csv)), 4-wide sharing cuts ternary from 0.57 to **0.31 adders/weight**. Int4 runs only fall by about 8%. This is not yet synthesised and is the most exposed to wiring cost. It is the most promising lead for future work.

### Proxy calibration

Before training against a proxy, [`calibrate_proxy.py`](scripts/calibrate_proxy.py) checks that it tracks real synthesis. It does this on 120 random and structured 32×32 matrices ([`results/calibration`](results/calibration/summary.json)):

| Check | Spearman ρ |
|---|---|
| CSD digit count vs Yosys cells (no sharing) | 0.97 |
| Adder count with sharing vs Yosys cells with sharing | 0.98 |

Each adder costs about **50 cells**. On matrices built to share, sharing cut adders by 55% but cells by only 42%, because shared partial sums are wider.

## Limitations

- **One seed, one block, small gaps.** Perplexity differences under about 0.2 are probably noise. Run `SEED=1 ./run_all.sh` and `SEED=2 ./run_all.sh` before trusting any ranking.
- **Test-set confound.** Fine-tuning uses WikiText-2 train and evaluation uses WikiText-2 test. The block adapts to the domain, so every fine-tuned run beats the fp32 model.
- **Gate count is not chip area.** No place-and-route was done, so wiring, fan-out of shared sums, timing (outputs are deep combinational adder trees with no pipelining) and power are all unmeasured.
- **Light logic optimisation.** ABC runs a plain `strash; map`. Its default optimisation script took more than 30 minutes per 32×32 tile. The counts are good for comparing runs but are not the best achievable.
- **Tiles, not the model.** Synthesis covers sampled 64×64 tiles. Sharing within a tile is limited by its 64 rows.
- **No comparison with ordinary hardware.** Every design here is a fixed-weight circuit. Whether any of them beats a small multiply-accumulate engine reading weights from SRAM is not tested.
- **The model doesn't fit the use case.** One GPT-2 block is about 4.7M weights, roughly 130M gates at these rates. Fixed-weight logic is far more practical for small edge models (wake word, activity, gesture) with about 10⁴–10⁶ weights.

## Next steps

1. Run 3 seeds of `proxy_int4_lam10`, `qat_int4_prune50` and `qat_ternary`, and report error bars.
2. Evaluate on held-out data from a different dataset.
3. Synthesise ternary with 4-wide sharing, and combine it with the adder proxy.
4. Switch to an edge-sized model (e.g. keyword spotting) and synthesise the whole model.
5. Run place-and-route on real PDKs (OpenLane + SkyWater 130) for area, timing and power. Compare against an SRAM + MAC baseline.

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
./run_all.sh                    # seed 0, 200 steps, lr 1e-3 -> runs_s0/, results/runs_s0/
SEED=1 ./run_all.sh             # another seed -> runs_s1/, results/runs_s1/
STEPS=600 NT=6 ./run_all.sh     # longer training, more tiles
```

Finished runs are skipped, so the script can be re-run after an interruption. Step by step:

| Step | Command | Output |
|---|---|---|
| 0. Calibrate the proxy against Yosys | `python scripts/calibrate_proxy.py` | `results/calibration/` |
| 1. Quantise / fine-tune one block | `python scripts/train_layer.py --name proxy_int4 --bits 4 --lam 3` | `runs_s0/<name>/weights.npz`, `metrics.json` |
| 2. Emit + synthesise sampled tiles | `python scripts/synth_tiles.py runs_s0/*` | `runs_s0/<name>/synth.json` |
| 3. Table + plot | `python scripts/report.py runs_s0/* --out results/runs_s0` | `summary.csv`, `gates_vs_ppl.png` |
| 4. Whole-matrix adder counts | `python scripts/full_adders.py runs_s0/* --out results/runs_s0/full_matrix_adders.csv` | adders at chunk 8 and 4 |

**Do step 0 first.** If either rank correlation falls below 0.9, the script warns you, and training would optimise the wrong thing.

## Code

- [`logicshrink/csd.py`](logicshrink/csd.py): CSD digits, vectorised digit-cost lookup, and training-free CSD-aware rounding.
- [`logicshrink/proxy.py`](logicshrink/proxy.py) (torch):
  - `FakeQuantLinear`: straight-through fake quantisation, with per-row scales, ternary or intN, and an optional pruning mask.
  - `adder_proxy`: expected CSD digits per weight under a soft (softmax) assignment to integer levels, so it is differentiable.
  - `ChunkCodebook`: a VQ-style loss that pulls k-wide row chunks toward shared integer patterns. Each column block has its own codebook, because hardware can only share a sum between rows that read the same inputs.
- [`logicshrink/tile.py`](logicshrink/tile.py): converts an integer tile to an adder-graph IR, with optional chunk sharing, and emits it as Verilog (`assign y3 = x0 - (x2 <<< 1) + p7 ...`). The tests re-evaluate the emitted Verilog and check it equals `W @ x` exactly.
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

A fair comparison should include the restricted-value-set training from the first two papers as a baseline. That is not yet implemented here.

## License

MIT. See [LICENSE](LICENSE).
