import numpy as np
from aero_scale_diag import (
    STANDARD_WINDOWS,
    classify_regime,
    compute_scale_observables,
    verify_grid_independence,
)


def _make_wake_field(pert_amp: float = 0.0, n_pts: int = 20000):
    rng = np.random.default_rng(7)
    x = rng.uniform(1.0, 2.5, n_pts)
    y = rng.uniform(-0.35, 0.35, n_pts)
    u = 1.0 - 0.3 * np.exp(-((y / 0.1) ** 2))
    v = 0.01 * np.sin(6 * x) * np.exp(-((y / 0.1) ** 2))
    if pert_amp > 0.0:
        u = u + pert_amp * np.sin(45 * x) * np.cos(45 * y) * np.exp(-((y / 0.12) ** 2))
        v = v + pert_amp * np.cos(45 * x) * np.sin(45 * y) * np.exp(-((y / 0.12) ** 2))
    return x, y, u, v


def test_reynolds_invariance_and_envelope_scaling():
    x, y, u, v = _make_wake_field(pert_amp=0.05)
    low_re = compute_scale_observables(x, y, u, v, re_c=1e5)
    high_re = compute_scale_observables(x, y, u, v, re_c=1e6)

    assert low_re["T_M"] == high_re["T_M"]
    assert low_re["j_bar"] == high_re["j_bar"]
    assert np.isclose(high_re["E_M"] / low_re["E_M"], 10.0, rtol=1e-3)


def test_separation_increases_high_tail_and_enstrophy():
    x, y, u0, v0 = _make_wake_field(pert_amp=0.0)
    _, _, u1, v1 = _make_wake_field(pert_amp=0.08)

    base = compute_scale_observables(x, y, u0, v0, re_c=3e6)
    sep = compute_scale_observables(x, y, u1, v1, re_c=3e6)

    assert sep["T_M"] > base["T_M"] * 5.0
    assert sep["j_bar"] > base["j_bar"]
    assert sep["enstrophy"] > base["enstrophy"]


def test_gate1_smooth_field_passes_grid_independence():
    x, y, u, v = _make_wake_field(pert_amp=0.04, n_pts=30000)
    g1 = verify_grid_independence(x, y, u, v, re_c=3e6, bounds=STANDARD_WINDOWS["wake"], frontier_m=3)
    assert g1["gate_1_passed"] is True
    assert g1["grid_sensitive"] is False


def test_nyquist_aliasing_flagged_as_numerical_contamination():
    rng = np.random.default_rng(11)
    x = rng.uniform(1.0, 2.5, 40000)
    y = rng.uniform(-0.35, 0.35, 40000)
    # High-wavenumber near-Nyquist oscillation that aliases on coarser auxiliary grids
    u = 1.0 + 0.15 * np.sin(260 * x) * np.cos(260 * y)
    v = 0.15 * np.cos(260 * x) * np.sin(260 * y)

    g1 = verify_grid_independence(x, y, u, v, re_c=3e6, frontier_m=4)
    diag = classify_regime(g1["levels"]["medium"], baseline_tm=0.005, grid_sensitive=g1["grid_sensitive"])
    assert g1["grid_sensitive"] is True
    assert diag["classification"] == "NUMERICAL_CONTAMINATION"
