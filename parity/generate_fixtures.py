"""Generate golden parity fixtures from the Python ressmith oracle.

Run inside the Python ressmith environment (it imports both `ressmith`
and `decline_curve`):

    cd ~/ressmith && uv run python ~/ressmith-rs/parity/generate_fixtures.py

Each output file holds one fixture family:

    {"family": str, "cases": [
        {"name": str, "inputs": {...}, "expected": {...},
         "rtol": float, "atol": float, "comparison": "allclose" | "sse_dominance"}
    ]}

Floats serialize via repr (shortest round-trip), so the Rust side parses
the exact f64 the oracle produced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ressmith.primitives import advanced_decline as adv
from ressmith.primitives import decline as dc

DEFAULT_OUT = Path(__file__).parent / "fixtures"


def _tolist(x: np.ndarray) -> list:
    """Floats, with non-finite values encoded as strings (JSON-safe).

    Overflow to inf is real oracle behavior (e.g. Duong at the m clamp) and
    stays part of the parity contract; the Rust harness decodes the strings.
    """
    out = []
    for v in np.asarray(x, dtype=float):
        v = float(v)
        if np.isfinite(v):
            out.append(v)
        elif np.isnan(v):
            out.append("nan")
        else:
            out.append("inf" if v > 0 else "-inf")
    return out


def synthetic_series(seed: int, n: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Noisy hyperbolic decline on an uneven calendar-day grid.

    The uneven monthly grid is deliberate: it is the input class that
    triggers L-BFGS-B ABNORMAL termination (the recovery contract's
    reason to exist).
    """
    rng = np.random.default_rng(seed)
    start = np.datetime64("2020-01-31")
    dates = np.arange(start, start + np.timedelta64(31 * n, "D"), np.timedelta64(1, "D"))
    month_ends = [d for d in dates if (d + np.timedelta64(1, "D")).astype("datetime64[M]") != d.astype("datetime64[M]")]
    t = np.array([(d - month_ends[0]) / np.timedelta64(1, "D") for d in month_ends[:n]], dtype=float)
    qi = float(rng.uniform(200.0, 2000.0))
    di = float(rng.uniform(0.002, 0.02))
    b = float(rng.uniform(0.2, 0.95))
    q = dc.arps_hyperbolic(t, qi, di, b)
    q = q * (1.0 + rng.normal(0.0, 0.03, size=len(t)))
    q = np.maximum(q, 0.1)
    return t, q


def family_arps_rates() -> dict:
    t = np.linspace(0.0, 3650.0, 200)
    cases = []
    qi, di = 1000.0, 0.005
    for b in [0.3, 0.5, 0.7, 0.9, 1.0]:
        cases.append({
            "name": f"hyperbolic_rate_b_{b}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b, "t": _tolist(t)},
            "expected": {"q": _tolist(dc.arps_hyperbolic(t, qi, di, b))},
            "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
        })
    cases.append({
        "name": "exponential_rate",
        "inputs": {"model": "arps_exponential", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"q": _tolist(dc.arps_exponential(t, qi, di))},
        "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
    })
    cases.append({
        "name": "harmonic_rate",
        "inputs": {"model": "arps_harmonic", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"q": _tolist(dc.arps_harmonic(t, qi, di))},
        "rtol": 0.0, "atol": 1e-9, "comparison": "allclose",
    })
    # b-routing edges: near 0 routes to exponential, near 1 to harmonic.
    for b_edge, label in [(1e-7, "b_near_zero"), (1.0 - 1e-7, "b_near_one")]:
        cases.append({
            "name": f"hyperbolic_routing_{label}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b_edge, "t": _tolist(t)},
            "expected": {"q": _tolist(dc.arps_hyperbolic(t, qi, di, b_edge))},
            "rtol": 0.0, "atol": 1e-12, "comparison": "allclose",
        })
    return {"family": "arps_rates", "cases": cases}


def family_arps_cums() -> dict:
    t = np.linspace(0.0, 3650.0, 120)
    qi, di = 800.0, 0.004
    cases = []
    for b in [0.3, 0.5, 0.9]:
        cases.append({
            "name": f"hyperbolic_cum_b_{b}",
            "inputs": {"model": "arps_hyperbolic", "qi": qi, "di": di, "b": b, "t": _tolist(t)},
            "expected": {"cum": _tolist(dc.cumulative_hyperbolic(t, qi, di, b))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    cases.append({
        "name": "exponential_cum",
        "inputs": {"model": "arps_exponential", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"cum": _tolist(dc.cumulative_exponential(t, qi, di))},
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    cases.append({
        "name": "harmonic_cum",
        "inputs": {"model": "arps_harmonic", "qi": qi, "di": di, "t": _tolist(t)},
        "expected": {"cum": _tolist(dc.cumulative_harmonic(t, qi, di))},
        "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
    })
    return {"family": "arps_cums", "cases": cases}


def family_advanced_rates() -> dict:
    t = np.linspace(0.0, 1800.0, 100)
    cases = []
    for qi, di, n in [(500.0, 0.01, 0.5), (500.0, 0.01, 1e-7), (1200.0, 2.0, 1.9)]:
        cases.append({
            "name": f"power_law_qi{qi}_di{di}_n{n}",
            "inputs": {"model": "power_law", "qi": qi, "di": di, "n": n, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.power_law_rate(t, qi, di, n))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    # Duong: include t=0 (dt floor) and m clamp boundaries.
    for qi, a, m in [(800.0, 0.5, 0.5), (800.0, 0.5, 0.0005), (800.0, 0.5, 1.5)]:
        cases.append({
            "name": f"duong_qi{qi}_a{a}_m{m}",
            "inputs": {"model": "duong", "qi": qi, "a": a, "m": m, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.duong_rate(t, qi, a, m))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    for qi, tau, beta in [(600.0, 300.0, 0.5), (600.0, 1.0, 1.0), (600.0, 1000.0, 0.1)]:
        cases.append({
            "name": f"sedm_qi{qi}_tau{tau}_beta{beta}",
            "inputs": {"model": "stretched_exponential", "qi": qi, "tau": tau, "beta": beta, "t": _tolist(t)},
            "expected": {"q": _tolist(adv.stretched_exponential_rate(t, qi, tau, beta))},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    return {"family": "advanced_rates", "cases": cases}


def family_variant_rates() -> dict:
    from ressmith.primitives.switch import hyperbolic_to_exponential_rate
    from ressmith.primitives.variants import fixed_terminal_decline_rate

    t = np.linspace(0.0, 1200.0, 80)
    cases = []
    for b in [0.0, 0.5]:
        q = hyperbolic_to_exponential_rate(t, 900.0, 0.008, b, 400.0, 0.002)
        cases.append({
            "name": f"switch_b_{b}",
            "inputs": {"model": "hyperbolic_to_exponential", "qi": 900.0, "di": 0.008,
                        "b": b, "t_switch": 400.0, "di_exp": 0.002, "t": _tolist(t)},
            "expected": {"q": _tolist(q)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    for b, t_switch in [(0.5, 300.0), (0.0, 0.0)]:
        q = fixed_terminal_decline_rate(t, 900.0, 0.008, b, t_switch, 0.004)
        cases.append({
            "name": f"fixed_terminal_b_{b}_switch_{t_switch}",
            "inputs": {"model": "fixed_terminal_decline", "qi": 900.0, "di": 0.008,
                        "b": b, "t_switch": t_switch, "di_terminal": 0.004, "t": _tolist(t)},
            "expected": {"q": _tolist(q)},
            "rtol": 1e-12, "atol": 0.0, "comparison": "allclose",
        })
    return {"family": "variant_rates", "cases": cases}


def family_fits() -> dict:
    """Fit parity via SSE dominance: Rust must match the Python SSE within
    (1 + 1e-6), and bit-match parameters when Python used the grid."""
    cases = []
    for seed in range(8):
        t, q = synthetic_series(seed)
        for model, fitter, param_names in [
            ("arps_exponential", dc.fit_arps_exponential, ["qi", "di"]),
            ("arps_hyperbolic", dc.fit_arps_hyperbolic, ["qi", "di", "b"]),
            ("arps_harmonic", dc.fit_arps_harmonic, ["qi", "di"]),
            ("power_law", adv.fit_power_law, ["qi", "di", "n"]),
            ("duong", adv.fit_duong, ["qi", "a", "m"]),
            ("stretched_exponential", adv.fit_stretched_exponential, ["qi", "tau", "beta"]),
        ]:
            params = fitter(t, q)
            if model == "arps_exponential":
                pred = dc.arps_exponential(t, params["qi"], params["di"])
            elif model == "arps_hyperbolic":
                pred = dc.arps_hyperbolic(t, params["qi"], params["di"], params["b"])
            elif model == "arps_harmonic":
                pred = dc.arps_harmonic(t, params["qi"], params["di"])
            elif model == "power_law":
                pred = adv.power_law_rate(t, params["qi"], params["di"], params["n"])
            elif model == "duong":
                pred = adv.duong_rate(t, params["qi"], params["a"], params["m"])
            else:
                pred = adv.stretched_exponential_rate(t, params["qi"], params["tau"], params["beta"])
            sse = float(np.sum((q - pred) ** 2))
            cases.append({
                "name": f"fit_{model}_seed{seed}",
                "inputs": {"model": model, "t": _tolist(t), "q": _tolist(q)},
                "expected": {"params": {k: float(params[k]) for k in param_names}, "sse": sse},
                "rtol": 1e-6, "atol": 0.0, "comparison": "sse_dominance",
            })
    # Grid-only fits (use_scipy=False): parameters must match bit-for-bit.
    for seed in [0, 3]:
        t, q = synthetic_series(seed)
        for model, fitter, param_names in [
            ("arps_exponential", dc.fit_arps_exponential, ["qi", "di"]),
            ("arps_hyperbolic", dc.fit_arps_hyperbolic, ["qi", "di", "b"]),
            ("arps_harmonic", dc.fit_arps_harmonic, ["qi", "di"]),
        ]:
            params = fitter(t, q, use_scipy=False)
            cases.append({
                "name": f"gridfit_{model}_seed{seed}",
                "inputs": {"model": model, "t": _tolist(t), "q": _tolist(q), "grid_only": True},
                "expected": {"params": {k: float(params[k]) for k in param_names}},
                "rtol": 0.0, "atol": 0.0, "comparison": "allclose",
            })
    return {"family": "fits", "cases": cases}


FAMILIES = {
    "arps_rates": family_arps_rates,
    "arps_cums": family_arps_cums,
    "advanced_rates": family_advanced_rates,
    "variant_rates": family_variant_rates,
    "fits": family_fits,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--families", nargs="*", default=sorted(FAMILIES))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.families:
        payload = FAMILIES[name]()
        path = args.out / f"{name}.json"
        path.write_text(json.dumps(payload, indent=1))
        print(f"wrote {path} ({len(payload['cases'])} cases)")


if __name__ == "__main__":
    main()
