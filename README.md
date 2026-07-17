# ressmith-rs

Rust-native rebuild of [ressmith](https://github.com/kylejones200/ressmith) — reservoir-engineering
workflows on a pure numerical kernel. Not a line-by-line port: a restructure
that keeps the Python library's numerical contracts and fixes its structural warts by construction.

## Workspace

| Crate | Purpose |
|---|---|
| `ressmith-core` | The kernel: decline models, fitting, reserves, economics, diagnostics, uncertainty. No IO, no parallelism. |
| `ressmith-flow` | Workflows (fit→forecast→econ, portfolio, backtesting, scenarios), CSV/config IO, rayon field runner. |
| `ressmith-cli` | `ressmith` binary: `fit | forecast | batch | report`. |
| `ressmith-py` | PyO3 bindings embedded in the drop-in `ressmith` wheel as `ressmith._engine`. |

## Python package

This repository builds the drop-in Python package:

```sh
maturin develop
python -c "import ressmith; print(ressmith.__version__)"
```

The pure-Python compatibility package lives in `python/ressmith` and preserves
the original import surface, including plotting and `ml_forecast` modules behind
their optional dependencies. Native Rust entry points are available through
`ressmith.native` and the compiled extension `ressmith._engine`.

## Parity with the Python oracle

The Python ressmith (plus the `decline-curve` kernel it delegates economics
to) is the numerical oracle. `parity/generate_fixtures.py` runs in the Python
environment and emits golden JSON fixtures; `cargo test` checks the Rust
kernel against them:

- Closed-form rates/cumulatives: 1e-9 absolute or tighter.
- Grid-fallback fits: parameter bit-parity (numpy-exact `linspace`, same
  iteration order, same tie-breaking; `serde_json/float_roundtrip` required).
- Optimizer fits: SSE dominance — Rust SSE ≤ Python SSE × (1 + 1e-6). The
  optimizer is bounded Nelder–Mead with restarts + grid polish instead of
  L-BFGS-B, so parameter trajectories differ; the fit quality may not regress.
- NPV: 1e-12 relative against `decline_curve.economics.npv_from_cashflow`.
- Physics kernels (IPR, PVT closed forms, volumetrics, drilling, well
  control, geostats, rock mechanics, rel-perm, coning, EOR, interference,
  formation pressure): 1e-12 relative against the Python primitives.

Regenerate fixtures:

```sh
cd ~/ressmith && uv run python ~/ressmith-rs/parity/generate_fixtures.py
```

## Design contracts kept from Python

- Arps b-routing thresholds (|b| < 1e-6 → exponential, |b−1| < 1e-6 → harmonic).
- Duong dt floor 1e-6, m clamp [0.001, 0.999]; power-law n floor 1e-6.
- Bounds table from `constraints.py`; ramp-aware initial guesses.
- Fit recovery contract: keep a finite optimizer candidate even without clean
  convergence, compare SSE against the deterministic grid, return the lower —
  applied uniformly to all models (the Python original only protected the
  Arps trio; intentional strictly-better divergence).
- NPV convention: effective per-period rate `(1+r)^(1/periods_per_year) − 1`,
  period 0 undiscounted.

## Scope

Core first: decline models (9), fitting, segmented declines, EUR/reserves,
economics, diagnostics, ensemble/Monte-Carlo, preprocessing, and the
fit→forecast→econ workflow layer. Reservoir physics (IPR/VLP/PVT, material
balance, RTA, rel-perm, coning, EOR, interference, pressure normalization,
production operations, and well-test helpers) lives under `core::physics::*`,
with workflow bundles in `ressmith-flow::physics`.

The 0.4.0 petrosmith consolidation is also represented in Rust:
volumetrics, drilling, drilling fluids, formation pressure, rock mechanics,
well control, and geostats variogram kernels, plus kick / formation-pressure
flow studies. The corresponding Python primitives/workflows remain available
for full drop-in parity. The Python `ml_forecast` subpackage
(torch/transformers wrappers) is retained as Python compatibility code rather
than rewritten in Rust.

## Verification

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
maturin build --release --out dist
python -m pip install dist/*.whl
pytest python/tests
```
