# Plastic Reservoir — Learning-Rule Ablation

*How much does the way a recurrent substrate learns actually matter — and can
biologically-plausible local rules (Hebbian, three-factor) close the gap to full
BPTT?*

One rate-based ReLU reservoir feeds a trained linear readout. The **same**
substrate is learned under **four interchangeable rules** on the **same** tasks,
so any accuracy difference is attributable to the learning rule alone:

| # | Condition | How `J` (recurrent weights) is updated | Global gradient? |
|---|-----------|-----------------------------------------|------------------|
| **C1** | Frozen reservoir (ESN) | never — random & fixed | no (readout only) |
| **C2** | Hebbian-plastic | local Oja + decay, unsupervised | no (readout only) |
| **C3** | Three-factor (e-prop-style) | eligibility trace × random-feedback learning signal | no — no weight transport, no BPTT |
| **C4** | BPTT (upper bound) | backprop-through-time | yes |

The decoder `W_out` is **always** trained by gradient with the *same* optimizer
and LR across conditions — only the pathway into `J` differs.

## Quick start

```bash
pip install -e ".[full]"
pytest tests/ -q                       # WP0–WP5 acceptance (no network needed)

# primary grid: 4 rules × 3 tasks × 3 seeds at n=1024  (Section 7.1)
python scripts/run_grid.py --grid primary --seeds 0 1 2 --n 1024
python -c "from prlib.eval import make_all_figures; make_all_figures()"
```

Or open **`notebooks/ablation_experiments.ipynb`** in Colab — it clones this
repo, installs the package, previews every grid, runs them (with a `QUICK`
toggle), and renders the figures + ablation table.

## Reservoir dynamics (identical across all four conditions)

```
pre_t = J h_{t-1} + W_in u_t + b
h_t   = (1 - α) h_{t-1} + α · ReLU(pre_t),     h_0 = 0
```

`α` (leak) sets the intrinsic timescale; `ρ` is the spectral-radius init
(edge-of-chaos). ReLU makes `h_t ≥ 0` and empirically sparse.

## Tasks

| Task registry name | Shape `(T, d_in)` | Role |
|--------------------|-------------------|------|
| `copy`             | `(2L+delay+1, vocab+2)` | memory-capacity probe (H4) |
| `smnist_row`       | `(28, 28)`  | primary credit assignment |
| `smnist_pixel`     | `(784, 1)`  | hard long-horizon (H2) |
| `psmnist`          | `(784, 1)`  | permuted, standard hard benchmark |
| `rand_cls`         | synthetic   | download-free task for tests/smoke |

## Hypotheses under test

- **H1** — accuracy order `C1 ≤ C2 ≤ C3 ≤ C4` on temporal-credit tasks.
- **H2** — the `C3 → C4` gap *widens* as the credit-assignment horizon grows.
- **H3** — where good features suffice and error is dense, `C2/C3 ≈ C4`.
- **H4** — decay `λ` trades memory capacity against plasticity (interior optimum
  on the copy task).

## Layout

```
prlib/
  config.py            dataclasses + YAML loader (WP0)
  data/                copy_task, smnist, rand_cls + SequenceBatch contract (WP1)
  model/
    reservoir.py       Section 3.2 dynamics + spectral utils (WP2)
    decoder.py         ReadoutHead / PolicyHead (WP4)
    rules/             frozen, hebbian, threefactor, bptt (WP3)
  train/
    supervised.py      train_one + evaluate (WP5)
    grid.py            primary / size / H4 grid builders (WP5)
    rl.py              Phase-2 reservoir RL agent (WP6, conditional)
  eval/
    metrics.py         accuracy, sparsity, linear probe, modularity, copy recall (WP7)
    plots.py           figures + ablation table (WP7)
configs/               base + C1–C4 YAMLs
scripts/               run_grid.py, run_rl.py
tests/                 WP0–WP5 acceptance tests
notebooks/             ablation_experiments.ipynb  ← Colab entry point
```

## Implementation notes (deviations from the plan, and why)

- **Hebbian stability.** On non-negative ReLU activity the plan's per-synapse Oja
  term does not bound a purely-potentiating Hebbian rule (`h_i` is the leaky-ReLU
  state, not the linear projection `J_iᵀh`, so the normalization is mismatched and
  `J` diverges within a single rollout). C2 therefore applies the plan's own
  stabilizer — **per-step spectral-radius homeostasis** — via a cheap warm-started
  power iteration (`Reservoir.renorm_spectral_fast_`), keeping the substrate at the
  edge of chaos. Toggle with `RuleCfg.homeostasis`.
- **Three-factor stability at large `n`.** C3's eligibility trace `e` has no
  `1/sqrt(n)` normalization (unlike `J`, `W_in`, and the feedback matrix `B`,
  which all do), so its contribution to `ΔJ` scales up with `n` in a way nothing
  in the plan's update compensates for. In a full 20-epoch run this can drift `J`
  to non-finite at `n≈1024+` (small `n` is unaffected over that many steps). Fixed
  by extending the same per-step spectral homeostasis used for C2 to C3. A
  `RuntimeError` is now also raised the instant `J` goes non-finite (in
  `train_one`), rather than letting a NaN-argmax collapse silently produce a
  misleadingly-finite accuracy (the giveaway: an *exact* match to the dataset's
  most-common-class prior, identical across seeds).
- **Spectral radius.** Exact `eigvals` at init (well-conditioned matrix); robust
  power iteration for the repeated mid-training renorms (LAPACK balancing can fail
  hard on the extreme-magnitude matrices Hebbian potentiation produces).
- **Truncated BPTT for classification.** The last `tbptt_k` steps carry the
  autograd graph (earlier steps run under `no_grad`), giving a clean credit
  horizon of exactly `tbptt_k` and bounded memory; full BPTT when `T ≤ tbptt_k`.
- **MNIST source.** `torchvision.datasets.MNIST` (reliable in Colab) rather than
  `datasets.load_dataset("mnist")`; the `SequenceBatch` contract is unchanged.
