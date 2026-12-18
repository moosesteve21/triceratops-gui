"""Regression tests for triceratops_validation.py (synthetic data, offline).

Run from the folder that holds the script:

    python -m pytest -q tests

Every test builds its own synthetic data; no MAST, Gaia or TRILEGAL access
is needed.  The tests cover the failure modes found while validating
TIC 229788204 (October 2026): clipped eclipse bottoms, a drifting ephemeris,
the TRICERATOPS pixel frame, per-sector dilution, secondary eclipses carried
by one event, and the timing analysis.
"""
import os
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import triceratops_validation as tv  # noqa: E402

RNG = np.random.default_rng(20261029)
P_TRUE, T0_TRUE, DUR = 93.83471, 1733.85618, 4.46 / 24.0


# ----------------------------------------------------------------- helpers
def _cfg(tmp_path, **kw):
    cfg = tv.Config(tic=1, outdir=str(tmp_path / "out"))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _times(cad_min=10.0, sectors=((1683, 1710), (1711, 1737), (1738, 1764),
                                  (1765, 1791), (1792, 1818), (1819, 1845),
                                  (2750, 2776), (2777, 2803), (2804, 2830),
                                  (2831, 2857), (2858, 2884))):
    """Two blocks of consecutive 27-d sectors (every phase seen >= twice)."""
    return np.concatenate([np.arange(a, b, cad_min / 1440.0) for a, b in sectors])


def _vshape(t, P, T0, dur, depth):
    """Symmetric V-shaped (grazing) eclipse of the given depth."""
    ph = (t - T0 + 0.5 * P) % P - 0.5 * P
    return 1.0 - depth * np.clip(1.0 - np.abs(ph) / (0.5 * dur), 0.0, None)


def _box(t, P, T0, dur, depth, phase=0.0):
    ph = (t - T0 - phase * P + 0.5 * P) % P - 0.5 * P
    return 1.0 - depth * (np.abs(ph) < 0.5 * dur)


# ------------------------------------------------------------- clipping
def test_clip_keeps_bottom_of_deep_eclipse():
    t = _times()
    f = _vshape(t, P_TRUE, T0_TRUE, DUR, 0.07) + RNG.normal(0, 0.002, t.size)
    e = np.full(t.size, 0.002)
    core = np.abs((t - T0_TRUE + 0.5 * P_TRUE) % P_TRUE - 0.5 * P_TRUE) < 0.02
    a = tv.clip_outliers(t, f, e, sigma=5.0)                    # no ephemeris
    b = tv.clip_outliers(t, f, e, sigma=5.0, P=P_TRUE, T0=T0_TRUE, dur=DUR)
    for tt in (a[0], b[0]):
        keep = np.abs((tt - T0_TRUE + 0.5 * P_TRUE) % P_TRUE - 0.5 * P_TRUE) < 0.02
        assert keep.sum() == core.sum()


def test_clip_removes_upward_spikes():
    t = _times()
    f = 1.0 + RNG.normal(0, 0.002, t.size)
    f[::500] += 0.05
    out = tv.clip_outliers(t, f, np.full(t.size, 0.002), sigma=5.0)
    assert np.nanmax(out[1]) < 1.02


# ------------------------------------------------------------- ephemeris
def test_scan_recovers_drifting_ephemeris(tmp_path):
    t = _times()
    f = _vshape(t, P_TRUE, T0_TRUE, DUR, 0.04) + RNG.normal(0, 0.002, t.size)
    cfg = _cfg(tmp_path)
    P1, T01, fit = tv.check_known_ephemeris(t, f, np.full(t.size, 0.002),
                                            93.846904, T0_TRUE, DUR, cfg)
    assert fit is not None and fit["ok"]
    assert abs(P1 - P_TRUE) < 2e-3


def test_scan_does_not_adopt_fit_to_clustered_transits(tmp_path):
    # Early sectors too noisy for single transits, the
    # last two sectors clean.  A fit to the late transits only must not be
    # extrapolated over the whole baseline.
    P, T0, dur, dep = 7.4421, 1570.30, 1.4 / 24, 1500e-6
    rng = np.random.default_rng(7)
    early = _times(10.0, ((1569, 1595), (2283, 2309), (3010, 3036)))
    late = _times(200 / 60, ((4080, 4106), (4107, 4133)))
    t = np.concatenate([early, late])
    sig = np.where(t < 4000, 0.010, 0.0006)
    f = _box(t, P, T0, dur, dep) + rng.normal(0, 1, t.size) * sig
    cfg = _cfg(tmp_path)
    P1, T01, fit = tv.check_known_ephemeris(t, f, sig, P, T0, dur, cfg)
    assert fit is not None and max(fit["epochs"]) - min(fit["epochs"]) < 10
    assert (P1, T01) == (P, T0)
    assert fit["ok"] is False          # 'auto' then falls back to the grid


def test_scan_does_not_rescan_with_a_short_baseline_fit(tmp_path):
    # The input ephemeris is right, but four strong dips early in the data
    # sit on a slightly different period, and a later sector has dips on that
    # period's extrapolation (in real data: noise peaks).  A first-pass fit of
    # the early dips does not constrain the late epochs; rescanning with it
    # would lock onto the late dips and adopt the wrong period.
    P, T0, dur, dep = 2.0, 1000.0, 0.05, 3000e-6
    P_wrong = P + 1.0 / 150             # 1 d (half a period) off by epoch 150
    rng = np.random.default_rng(11)
    t = np.concatenate([np.arange(999.0, 1025.0, 2 / 1440),
                        np.arange(1290.0, 1310.0, 2 / 1440)])
    f = 1.0 + rng.normal(0, 3e-4, t.size)
    for e in (1, 2, 11, 12, *range(145, 156)):
        f[np.abs(t - (T0 + e * P_wrong)) < 0.5 * dur] -= dep
    cfg = _cfg(tmp_path)
    P1, T01, fit = tv.check_known_ephemeris(t, f, np.full(t.size, 3e-4), P, T0, dur, cfg)
    assert fit is not None and max(fit["epochs"]) <= 12, fit
    assert (P1, T01) == (P, T0)
    assert fit["ok"] is False


def test_net_retry_retries_then_gives_up(monkeypatch):
    monkeypatch.setitem(tv.NET, "wait", 0.0)
    monkeypatch.setitem(tv.NET, "retries", 3)
    calls = []

    def flaky(x, fail=2):
        calls.append(x)
        if len(calls) <= fail:
            raise ConnectionError("MAST stopped responding")
        return x * 2

    assert tv._net_retry(flaky, 21) == 42 and len(calls) == 3
    calls.clear()
    with pytest.raises(ConnectionError):
        tv._net_retry(flaky, 1, fail=5)
    assert len(calls) == 3


def test_network_timeout_fills_in_only_a_missing_timeout(monkeypatch):
    from astroquery.query import BaseQuery
    seen = []

    def rec_request(self, method, url, params=None, timeout=None, **kw):
        seen.append(timeout)

    def rec_download(self, url, local_filepath, timeout=None, **kw):
        seen.append(timeout)

    monkeypatch.setattr(BaseQuery, "_request", rec_request)
    monkeypatch.setattr(BaseQuery, "_download_file", rec_download)
    monkeypatch.setitem(tv.NET, "timeout", tv.NET["timeout"])
    q = BaseQuery()
    tv.set_network_timeout(42)
    q._request("GET", "u")                        # astroquery's MAST calls: no timeout
    q._request("GET", "u", timeout=5)             # an explicit timeout is kept
    q._download_file("u", "f")                    # TESScut download: no timeout
    q._download_file("u", "f", None)              # passed positionally: left alone
    tv.set_network_timeout(42)                    # idempotent: no double wrapping
    q._download_file("u", "f", timeout=None)
    tv.set_network_timeout(0)                     # 0 restores astroquery's behaviour
    q._request("GET", "u")
    assert seen == [42, 5, 42, None, 42, None]
    assert BaseQuery._request is rec_request


def test_prefetch_downloads_every_size_a_run_reads(tmp_path, monkeypatch):
    import json
    cfg = _cfg(tmp_path, exclude_sectors=[33])
    assert tv.prefetch_cutout_sizes(cfg) == [10, 22]          # photometry, TRICERATOPS
    cfg.vet_neighbours = True
    assert tv.prefetch_cutout_sizes(cfg) == [10, 22, 23]      # + neighbour vetting
    seen = {}
    monkeypatch.setattr(tv, "find_tess_sectors",
                        lambda tic, cfg=None, use_cache=True:
                        seen.update(use_cache=use_cache) or np.array([6, 33, 87]))
    cached = {(6, 10)}
    monkeypatch.setattr(tv, "_find_cached_tesscut",
                        lambda root, s, size, tic, cfg: "x" if (s, size) in cached else None)
    got = []

    def fake_load(tic, s, size, cfg, **kw):
        if (s, size) == (87, 23):
            raise RuntimeError("MAST 502")
        got.append((s, size))

    monkeypatch.setattr(tv, "_load_tesscut_tpf", fake_load)
    rec = tv.prefetch_tesscut(cfg)
    assert seen["use_cache"] is False       # the full sector list, never the cached subset
    assert got == [(6, 22), (6, 23), (87, 10), (87, 22)]     # sector 33 excluded
    assert rec["cached"] == 1 and rec["downloaded"] == 4
    assert rec["failed"] == [dict(sector=87, size=23, error="MAST 502")]
    on_disk = json.load(open(cfg.path("prefetch_TIC1.json")))
    assert on_disk["sectors"] == [6, 87] and on_disk["sizes"] == [10, 22, 23]


def test_refine_from_transits_needs_full_baseline(tmp_path):
    cfg = _cfg(tmp_path)
    dur = 1.3 / 24

    def dt_for(epochs, slope_min):
        return np.array([(int(e), 1570.3 + e * 7.4421, 1.5e-3, 2e-4, 100, 1.0,
                          (e - epochs[0]) * slope_min / 1440 + 0.5 / 1440 * (-1) ** i,
                          3.0 / 1440, 7.0, 50.0)
                         for i, e in enumerate(epochs)], dtype=tv._PT_DTYPE)

    clustered = dt_for([312, 313, 315], 2.0)
    r = tv.refine_ephemeris_from_transits(clustered, 7.4421, 1570.3, dur, cfg,
                                          epochs_data=[0, 1, 90, 180, 312, 313, 315])
    assert r["updated"] is False and r["worst_epoch"] == 0
    spread = dt_for([0, 1, 90, 180, 312, 313, 315], 0.01)
    r = tv.refine_ephemeris_from_transits(spread, 7.4421, 1570.3, dur, cfg)
    assert r["updated"] is True


def test_mask_other_transits():
    t = np.arange(0.0, 30.0, 0.01)
    sd = SimpleNamespace(time=t, flux=np.ones(t.size), flux_err=np.ones(t.size),
                         cen_x=np.zeros(t.size), cen_y=np.zeros(t.size))
    n = tv.mask_other_transits(sd, [(10.0, 5.0, 0.2)])      # transits at 5, 15, 25
    assert sd.time.size == t.size - n and 80 < n < 100       # 3 x 0.3 d
    assert sd.flux.size == sd.cen_y.size == sd.time.size
    assert np.min(np.abs(((sd.time - 5.0 + 5.0) % 10.0) - 5.0)) >= 0.15 - 1e-9


def test_transit_edge_distance():
    t = np.concatenate([np.arange(100.0, 110.0, 0.01), np.arange(110.5, 120.0, 0.01)])
    d = tv.transit_edge_distance(t, [100.2, 105.0, 109.8, 110.7, 130.0])
    assert np.allclose(d, [0.2, 5.0, 0.19, 0.2, 0.0], atol=0.02)


def test_transit_coverage():
    cad = 200 / 86400
    t = np.arange(100.0, 120.0, cad)
    dur = 2.25 / 24
    # a 1.86 h block masked on the transit at 105 (another planet's transit)
    t = t[np.abs(t - 105.0) > 0.75 * 1.24 / 24]
    cov = tv.transit_coverage([t, np.arange(130.0, 140.0, 0.5 / 24)],
                              [103.0, 105.0, 105.8, 125.0, 135.0], dur)
    assert cov[0] > 0.97 and cov[2] > 0.97 and cov[4] > 0.97   # 30-min sector too
    assert 0.1 < cov[1] < 0.25 and cov[3] == 0.0


def test_low_coverage_transits_are_flagged_and_left_out(tmp_path):
    P, T0, dur, cad = 5.0, 100.0, 2.25 / 24, 200 / 86400
    t = np.arange(98.0, 151.0, cad)
    t = t[np.abs(t - (T0 + 4 * P)) > 0.07]                    # epoch 4 mostly masked
    sd = SimpleNamespace(sector=1, time=t, g_target=1.0, aperture_kind="optimal")
    depths = [1.0e-3] * 10
    depths[4] = -0.6e-3                                       # the broken fit
    dt = np.array([(e, T0 + e * P, d, 1e-4, 100, 1.0, 0.0, 1e-3, d / 1e-4, 50.0)
                   for e, d in enumerate(depths)], dtype=tv._PT_DTYPE)
    cfg = _cfg(tmp_path, _dilution_applied=True)
    tv.report_depths_per_sector(dt, [sd], cfg, dur=dur)
    s = tv._summary(cfg)
    assert s["low_coverage_epochs"] == [4] and s["edge_transit_epochs"] == []
    assert s["odd_even_sigma"] > 5 and s["odd_even_sigma_excl_edge"] < 0.1
    assert s["depth_chi2_red_excl_edge"] < 0.1
    # without a duration nothing is judged on coverage
    cfg2 = _cfg(tmp_path, _dilution_applied=True)
    tv.report_depths_per_sector(dt, [sd], cfg2)
    assert "low_coverage_epochs" not in tv._summary(cfg2)


def test_grid_finds_shallow_transit(tmp_path):
    t = _times(cad_min=3.33)
    P, T0, dep = 50.123, 1700.40, 1500e-6
    f = _box(t, P, T0, DUR, dep) + RNG.normal(0, 0.002, t.size)
    res = tv.fold_grid_search(t, f, P + 0.002, T0 + 0.05, DUR, 0.5)
    assert res["snr"] > 7
    assert abs(res["P"] - P) < 1e-3


# ---------------------------------------------------------- dilution / PSF
def _wcs(crval=(283.8916, 67.9079)):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.crpix = [5.5, 5.5]
    w.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    w.wcs.crval = list(crval)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _field():
    # target at the centre, a 1-mag fainter neighbour 1.6 px to the east
    ra0, de0 = 283.8916, 67.9079
    dra = 1.6 * 21.0 / 3600.0 / np.cos(np.radians(de0))
    return pd.DataFrame(dict(ID=[1, 2, 3], ra=[ra0, ra0 + dra, ra0 - 0.02],
                             dec=[de0, de0, de0 + 0.01], Tmag=[12.1, 13.1, 15.0]))


def test_optimal_aperture_is_less_diluted(tmp_path):
    cfg = _cfg(tmp_path)
    w, fdf = _wcs(), _field()
    rows, cols = np.mgrid[0:10, 0:10].astype(float)
    xs, ys = tv.star_pixels(fdf, w, 0, 0)
    _, tot = tv.psf_model_images(xs, ys, fdf["Tmag"], cols, rows, 0.75)
    img = 1e5 * tot / tot.max() + 50.0           # plus a flat sky
    mask = tv.optimal_aperture(img, w, 0, 0, fdf, cfg)
    ap_opt = np.column_stack([cols[mask], rows[mask]]).astype(int)
    perc = img > np.percentile(img, 85)
    ap_pct = np.column_stack([cols[perc], rows[perc]]).astype(int)
    g_opt = tv.target_fraction(ap_opt, w, 0, 0, fdf, 0.75)
    g_pct = tv.target_fraction(ap_pct, w, 0, 0, fdf, 0.75)
    assert mask.sum() >= cfg.aperture_min_pix
    assert g_opt > g_pct


def test_dilution_correction_applied_once(tmp_path):
    cfg = _cfg(tmp_path, dilution_mode="sector")
    t = np.arange(0, 10, 0.01)
    f = 1.0 - 0.02 * (np.abs(t - 5) < 0.1)
    sd = tv.SectorData(sector=1, time=t, flux=f * 1000, flux_err=np.full(t.size, 1.0),
                       ap_pixels=np.zeros((1, 2), int), cen_x=t * 0, cen_y=t * 0,
                       g_target=0.4)
    tv.detrend_sector(sd, 1.0, cfg)
    tv.renormalize_sector_oot(sd, cfg)
    d1 = 1 - np.min(sd.norm_flux)
    tv.renormalize_sector_oot(sd, cfg)           # a second call must not re-apply
    d2 = 1 - np.min(sd.norm_flux)
    assert abs(d1 - 0.05) < 0.005
    assert abs(d2 - d1) < 1e-3


def test_fit_source_position_guess_stays_on_target():
    rows, cols = np.mgrid[0:10, 0:10].astype(float)
    img = (3e4 * np.exp(-((cols - 2) ** 2 + (rows - 1.5) ** 2) / 2)   # brighter
           + 1e4 * np.exp(-((cols - 5.2) ** 2 + (rows - 4.8) ** 2) / 2))
    free = tv.fit_source_position(img, None, cfg=tv.Config.__new__(tv.Config))
    held = tv.fit_source_position(img, None, cfg=tv.Config.__new__(tv.Config),
                                  guess=(5.0, 5.0), box=1.0)
    assert abs(free["x"] - 2.0) < 0.3                  # jumps to the bright star
    assert abs(held["x"] - 5.2) < 0.3 and abs(held["y"] - 4.8) < 0.3


# --------------------------------------------------------- secondary
def test_secondary_detected_and_single_event_rejected():
    t = _times(cad_min=10.0)
    f = 1.0 + RNG.normal(0, 0.002, t.size)
    f2 = f * _box(t, P_TRUE, T0_TRUE, DUR, 3000e-6, phase=0.37)
    r = tv.secondary_eclipse_search(t, f2, P_TRUE, T0_TRUE, DUR)
    assert r["detected"] and abs(r["phase"] - 0.37) < 0.01
    # one 3000 ppm dip in a single orbit only
    f3 = f.copy()
    tc = T0_TRUE + (11 + 0.68) * P_TRUE
    sel = np.abs(t - tc) < DUR
    f3[sel] -= 0.004
    r3 = tv.secondary_eclipse_search(t, f3, P_TRUE, T0_TRUE, DUR)
    near = [c for c in r3["candidates"] if abs(c["phase"] - 0.68) < 0.01]
    assert not r3["detected"] or abs(r3["phase"] - 0.68) > 0.01
    assert all(not c["coherent"] for c in near)


def test_planck_ratio_temperature():
    assert abs(tv._planck_ratio_temperature(1.0, 4000.0) - 4000.0) < 1.0
    assert tv._planck_ratio_temperature(0.01, 4000.0) < 2500.0


# ----------------------------------------------------- per-transit / LD
def test_per_transit_ld_consistent_between_cadences(tmp_path):
    cfg = _cfg(tmp_path)
    P, p, aRs, b = P_TRUE, 0.3, 115.0, 1.05           # grazing, V-shaped
    model = lambda ph: tv.limb_darkened_lc(np.asarray(ph, float), P, p, aRs, b,
                                           0.34, 0.30)
    secs = []
    t_all, f_all = [], []
    for (a, c), cad in (((1720, 1745), 30.0), ((2850, 2875), 200 / 60.0),
                        ((1915, 1940), 30.0), ((3320, 3345), 200 / 60.0)):
        t = np.arange(a, c, cad / 1440.0)
        ph = (t - T0_TRUE + 0.5 * P) % P - 0.5 * P
        f = tv._cadence_smoothed(model, cad / 1440.0)(ph) + RNG.normal(0, 0.001, t.size)
        secs.append(SimpleNamespace(sector=len(secs) + 1, time=t, cadence_d=cad / 1440.0))
        t_all.append(t)
        f_all.append(f)
    t, f = np.concatenate(t_all), np.concatenate(f_all)
    dt = tv.per_transit_depths_ld(t, f, np.full(t.size, 0.001), secs, P,
                                  T0_TRUE, 0.25, {"model_intrinsic": model}, cfg)
    assert dt is not None and dt.size == 4
    # 30-min and 200-s transits give the same (intrinsic) depth
    grid = np.linspace(-0.3, 0.3, 3001)
    d_int = 1.0 - np.min(model(grid))
    long_ = np.isin(dt["epoch"], [0, 2])
    def wm(sel):
        w = 1 / dt["e_depth"][sel] ** 2
        return np.sum(w * dt["depth"][sel]) / np.sum(w), 1 / np.sqrt(np.sum(w))
    m30, e30 = wm(long_)
    m2, e2 = wm(~long_)
    assert abs(m30 - m2) < 3 * np.hypot(e30, e2)
    assert abs(m2 - d_int) < 4 * e2


# ------------------------------------------------------------ timing
def test_etv_recovers_ltte_and_odd_even(tmp_path):
    cfg = _cfg(tmp_path)
    E = np.arange(0, 40)
    t = T0_TRUE + E * P_TRUE + (6.0 / 1440) * np.sin(2 * np.pi * E * P_TRUE / 1200.0)
    dt = np.array([(int(e), T0_TRUE + e * P_TRUE, 0.05, 0.001, 50, 1.0,
                    tt - (T0_TRUE + e * P_TRUE), 0.5 / 1440, 50.0, 100.0)
                   for e, tt in zip(E, t)], dtype=tv._PT_DTYPE)
    out = tv.etv_analysis(dt, P_TRUE, T0_TRUE, cfg, 1)
    assert out["ltte_dchi2"] > 50
    assert abs(out["ltte_best_P"] - 1200) / 1200 < 0.1
    # odd eclipses 3 min late (binary at 2P with e cos w != 0)
    t2 = T0_TRUE + E * P_TRUE + (E % 2) * 3.0 / 1440
    dt2 = dt.copy()
    dt2["dTc"] = t2 - dt2["Tc"]
    out2 = tv.etv_analysis(dt2, P_TRUE, T0_TRUE, cfg, 1)
    assert abs(out2["odd_even_dt_min"] - 3.0) < 0.5


def test_etv_significance_scaled_when_errors_underestimated(tmp_path):
    # TOI-7930.02-like: pure timing noise of 18 min with quoted errors of
    # 4 min (chi2_red ~ 20).  Nothing should look significant.
    cfg = _cfg(tmp_path)
    rng = np.random.default_rng(3)
    E = np.sort(rng.choice(np.arange(0, 800), 26, replace=False))
    oc = rng.normal(0, 18.0 / 1440, E.size)
    dt = np.array([(int(e), T0_TRUE + e * 3.18, 1e-3, 3e-4, 40, 1.0,
                    o, 4.0 / 1440, 3.0, 9.0) for e, o in zip(E, oc)],
                  dtype=tv._PT_DTYPE)
    out = tv.etv_analysis(dt, 3.18, T0_TRUE, cfg, 1)
    assert out["chi2_red"] > 8
    assert abs(out["odd_even_dt_min"]) / out["odd_even_dt_err_min"] < 3
    assert out["ltte_dchi2"] < 15 and out["dchi2_quad"] < 9


def test_etv_also_reported_without_flagged_transits(tmp_path):
    # two low-coverage transits with wandering mid-times (-44 and +36 min)
    # inflate the O-C scatter; without them the timing is clean.  Both
    # values are reported, the all-transit value stays the main one.
    cfg = _cfg(tmp_path)
    rng = np.random.default_rng(7)
    E = np.arange(0, 14)
    oc = rng.normal(0, 2.0 / 1440, E.size)
    oc[3], oc[8] = -44.0 / 1440, 36.0 / 1440
    dt = np.array([(int(e), T0_TRUE + e * P_TRUE, 1e-3, 1e-4, 40, 1.0,
                    o, 2.0 / 1440, 10.0, 20.0) for e, o in zip(E, oc)],
                  dtype=tv._PT_DTYPE)
    out0 = tv.etv_analysis(dt, P_TRUE, T0_TRUE, cfg, 1)
    assert "rms_min_excl_flagged" not in out0      # nothing flagged yet
    tv._summary(cfg).update(edge_transit_epochs=[], low_coverage_epochs=[3, 8])
    log = tmp_path / "etv.log"
    with open(log, "w", encoding="utf-8") as fh:
        out = tv.etv_analysis(dt, P_TRUE, T0_TRUE, cfg, 1, log=fh)
    for k in ("rms_min", "chi2_red", "odd_even_dt_min", "dchi2_quad", "ltte_dchi2"):
        assert out[k] == pytest.approx(out0[k])    # main values unchanged
    assert out["chi2_red"] > 50
    assert out["chi2_red_excl_flagged"] < 3 and out["n_excl_flagged"] == 12
    assert out["rms_min_excl_flagged"] < 4 < out["rms_min"]
    assert out["flagged_epochs"] == [3, 8]
    etv = tv._summary(cfg)["etv"]
    assert etv["chi2_red_excl_flagged"] == out["chi2_red_excl_flagged"]
    assert etv["flagged_epochs"] == [3, 8]
    assert not any(k.startswith("_") for k in etv)
    text = log.read_text(encoding="utf-8")
    assert "flagged transits (epochs 3, 8)" in text
    assert "without the flagged transits" in text


def test_missing_parity_points_to_2p():
    def diag(depths):
        dt = np.array([(e, T0_TRUE + e * 3.0, d, 2.5e-4, 40, 1.0, 0.0, 0.003, d / 2.5e-4, 0.0)
                       for e, d in depths], dtype=tv._PT_DTYPE)
        return tv.depth_diagnostics(dt)
    # every transit at even epochs, none at the two odd ones: period is 2P
    d = diag([(0, 1.1e-3), (2, 0.9e-3), (102, 1.2e-3), (103, -0.4e-3),
              (104, 1.0e-3), (351, 0.1e-3), (352, 0.95e-3)])
    assert tv.missing_parity(d) == "odd"
    # an EB at P with a shallower but detected secondary: not "absent"
    d = diag([(0, 1.1e-3), (1, 0.6e-3), (2, 1.0e-3), (3, 0.55e-3), (4, 1.05e-3)])
    assert tv.missing_parity(d) is None
    # equal depths
    d = diag([(e, 1.0e-3) for e in range(6)])
    assert tv.missing_parity(d) is None


# ------------------------------------------------------------ helpers
def test_exptime_kwargs_and_effective_exposure(tmp_path):
    cfg = _cfg(tmp_path)
    cfg._tri_exptime = 0.01

    def calc_probs(time, flux_0, exptime=0.00139, nsamples=20):
        return None
    kw = tv._exptime_kwargs(calc_probs, cfg)
    assert kw == {"exptime": 0.01, "nsamples": cfg.tri_nsamples}
    secs = [SimpleNamespace(time=np.arange(0, 1, 30 / 1440)),
            SimpleNamespace(time=np.arange(0, 1, 2 / 1440))]
    et = tv.effective_exposure_d(secs, 10.0) * 1440
    assert 10.0 < et < 30.0


def test_scenario_classes_sum_to_one():
    names = ["TP", "EB", "EBx2P", "PTP", "PEB", "PEBx2P", "STP", "SEB", "SEBx2P",
             "DTP", "DEB", "DEBx2P", "BTP", "BEB", "BEBx2P"]
    p = np.full(len(names), 1.0 / len(names))
    cl = tv.scenario_class_probs(p, names)
    assert abs(sum(v for _, v in cl) - 1.0) < 1e-9


def test_secondary_search_ignores_primary_eclipse():
    t = _times(cad_min=10.0)
    f = _vshape(t, P_TRUE, T0_TRUE, DUR, 0.07) + RNG.normal(0, 0.002, t.size)
    r = tv.secondary_eclipse_search(t, f, P_TRUE, T0_TRUE, DUR)
    assert not r["detected"]


class _MockTarget:
    """calc_probs with heavy-tailed Monte Carlo evidences (non-converged)."""
    names = ["TP", "EB", "EBx2P", "PTP", "PEB", "PEBx2P", "STP", "SEB",
             "SEBx2P", "DTP", "DEB", "DEBx2P", "BTP", "BEB", "BEBx2P"]

    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.sectors = []
        self.stars = pd.DataFrame(dict(ID=[1], Tmag=[12.0], tdepth=[0.07],
                                       fluxratio=[1.0]))
        self.calls = []

    def calc_probs(self, time, flux_0, flux_err_0, P_orb, exptime=0.00139,
                   nsamples=20, **kw):
        self.calls.append(dict(exptime=exptime, nsamples=nsamples))
        base = np.array([-100, -80, -81, -110, -85, -86, -120, -90, -91,
                         -105, -95, -96, -300, -200, -150], float)
        # an occasional lucky draw dominates the evidence (heavy tail)
        lnZ = base + self.rng.normal(0, 0.3, base.size)
        if self.rng.random() < 0.15:
            lnZ[1] += 6.0
        self.lnZ = lnZ
        p, fpp, nfpp = tv._probs_from_lnZ(lnZ)
        self.FPP, self.NFPP = fpp, nfpp
        self.probs = pd.DataFrame(dict(scenario=self.names, prob=p))


def test_run_triceratops_converges_classes_and_exptime(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, n_iter=5, tri_max_iter=40, tri_time_budget=60,
               tri_sensitivity=False, tri_conv_max_share=0.5)
    cfg._tri_exptime = 14.0 / 1440
    monkeypatch.setattr(tv, "nfpp_input_summary", lambda *a, **k: None)
    tgt = _MockTarget()
    lc = SimpleNamespace(time=SimpleNamespace(value=np.linspace(-0.3, 0.3, 50)),
                         flux=SimpleNamespace(value=np.ones(50)),
                         flux_err=SimpleNamespace(value=np.full(50, 1e-3)))
    _, fpps, nfpps, _ = tv.run_triceratops(tgt, [], 1, 0.07, 93.8, lc, cfg,
                                           sigma=7e-4)
    assert len(tgt.calls) >= 5
    assert all(abs(c["exptime"] - 14.0 / 1440) < 1e-12 for c in tgt.calls)
    cls = cfg._summary.get("scenario_classes")
    assert cls and abs(sum(cls.values()) - 1.0) < 1e-6
    eb = [v for k, v in cls.items() if k.startswith("eclipsing binary")][0]
    assert eb > 0.99


# ---- open issues 5-7 of the KESTREL comparison (S. Price, Nov 2026) --------
def test_eb_evidence_secondary_and_parity():
    import triceratops_validation as tv
    from types import SimpleNamespace
    cfg = SimpleNamespace(eb_veto_odd_even_sigma=3.0)
    ev = tv.eb_evidence({"secondary": {"detected": True, "phase": 0.5,
                                       "depth_ppm": 4477.0},
                         "odd_even_sigma": 3.7}, cfg)
    assert len(ev) == 2 and "phase 0.500" in ev[0] and "3.7 sigma" in ev[1]
    ev = tv.eb_evidence({"missing_parity": "odd", "odd_even_sigma": 7.1}, cfg)
    assert len(ev) == 1 and "2P" in ev[0]
    assert tv.eb_evidence({"secondary": {"detected": False},
                           "odd_even_sigma": 1.2}, cfg) == []


def test_ld_depth_kept_when_b_unconstrained():
    import triceratops_validation as tv
    from types import SimpleNamespace
    cfg = SimpleNamespace(ld_b_unconstrained_err=0.3, ld_depth_max_sigma=3.0)
    diag = {"depth": 210e-6, "depth_err": 15e-6}
    loose = {"depth_ppm": 154.0, "params": {"b": (0.2, 12.0)}}
    stuck = {"depth_ppm": 154.0, "params": {"b": (0.0, 7e-5)}}
    far = {"depth_ppm": 154.0, "params": {"b": (0.5, 0.05)}}
    ok = {"depth_ppm": 220.0, "params": {"b": (0.9, 0.012)}}
    assert "unconstrained" in tv.ld_depth_keep_reason(loose, 210e-6, diag, cfg)
    assert "b = 0" in tv.ld_depth_keep_reason(stuck, 210e-6, diag, cfg)
    assert "sigma" in tv.ld_depth_keep_reason(far, 210e-6, diag, cfg)
    assert tv.ld_depth_keep_reason(ok, 210e-6, diag, cfg) == ""


def test_fold_centre_depth():
    import triceratops_validation as tv
    from types import SimpleNamespace
    dur = 0.05
    ph = np.linspace(-0.1, 0.1, 401)
    rng = np.random.default_rng(3)
    fl = 1.0 + rng.normal(0, 20e-6, ph.size)
    fl[np.abs(ph) < 0.5 * dur] -= 300e-6
    d, e = tv.fold_centre_depth(SimpleNamespace(time=ph, flux=fl), dur)
    assert abs(d - 300e-6) < 10e-6 and 0 < e < 10e-6
    d, e = tv.fold_centre_depth(SimpleNamespace(time=ph[:5], flux=fl[:5]), dur)
    assert np.isnan(d) and np.isnan(e)


def test_per_transit_depth_falls_back_to_fold_for_weak_transits():
    import triceratops_validation as tv
    from types import SimpleNamespace
    cfg = SimpleNamespace(per_transit_min_snr=3.0)
    weak = np.full(300, 1.1)
    strong = np.full(20, 8.0)
    # weak transits, mean ~40 % deeper than the fold: replaced
    why = tv.per_transit_depth_fallback_reason(427e-6, weak, 298e-6, 8e-6, cfg)
    assert "median S/N 1.1" in why and "298" in why
    # strong transits: a shallower fold may be smeared; keep the mean
    assert tv.per_transit_depth_fallback_reason(427e-6, strong, 298e-6, 8e-6, cfg) == ""
    # weak but consistent with the fold (< 30 %): keep
    assert tv.per_transit_depth_fallback_reason(320e-6, weak, 298e-6, 8e-6, cfg) == ""
    # weak, different by > 30 % but within 3 sigma of a noisy fold: keep
    assert tv.per_transit_depth_fallback_reason(427e-6, weak, 298e-6, 60e-6, cfg) == ""
    # mean shallower than the fold: not the free-mid-time bias; keep
    assert tv.per_transit_depth_fallback_reason(200e-6, weak, 298e-6, 8e-6, cfg) == ""
    # no fold depth: keep
    assert tv.per_transit_depth_fallback_reason(427e-6, weak, np.nan, np.nan, cfg) == ""
    assert tv.depth_disagrees_with_fold(427e-6, 298e-6, 8e-6)
    assert not tv.depth_disagrees_with_fold(427e-6, 298e-6, 60e-6)


def test_no_transit_reason_stops_on_non_positive_depth():
    import triceratops_validation as tv
    # a dip: TRICERATOPS may run, even when weak
    assert tv.no_transit_reason(300e-6, 250e-6, 40e-6) == ""
    assert tv.no_transit_reason(20e-6) == ""
    # negative, zero or non-finite adopted depth: stop
    why = tv.no_transit_reason(-40e-6, -5e-6, 30e-6)
    assert "-40 ppm" in why and "no transit" in why and "-5 +/- 30" in why
    assert "no transit" in tv.no_transit_reason(0.0)
    assert "not finite" in tv.no_transit_reason(np.nan)
    # fold depth unknown: the reason still stands, without the fold part
    assert "fold" not in tv.no_transit_reason(-150e-6, np.nan, np.nan)


def test_sector_transit_snr():
    import triceratops_validation as tv
    rng = np.random.default_rng(5)
    P, T0, dur = 2.0, 0.3, 0.1
    t = np.arange(0, 27, 2 / 1440)
    noise = rng.normal(0, 500e-6, t.size)
    ph = (t - T0 + 0.5 * P) % P - 0.5 * P
    f = 1.0 + noise - np.where(np.abs(ph) < 0.5 * dur, 1000e-6, 0.0)
    assert tv.sector_transit_snr(t, f, P, T0, dur) > 10
    # no transit in this sector: S/N near 0
    assert abs(tv.sector_transit_snr(t, 1.0 + noise, P, T0, dur)) < 3
    # no in-transit data
    assert np.isnan(tv.sector_transit_snr(t[np.abs(ph) > dur],
                                          f[np.abs(ph) > dur], P, T0, dur))


def test_sector_transit_snr_survives_bad_cadences():
    """One -18 % cadence rejected a good sector (S/N 6.3 came out as 1.6)."""
    import triceratops_validation as tv
    rng = np.random.default_rng(5)
    P, T0, dur = 2.0, 0.3, 0.1
    t = np.arange(0, 27, 2 / 1440)
    noise = rng.normal(0, 500e-6, t.size)
    ph = (t - T0 + 0.5 * P) % P - 0.5 * P
    in_tr = np.abs(ph) < 0.5 * dur
    f = 1.0 + noise - np.where(in_tr, 1000e-6, 0.0)
    clean = tv.sector_transit_snr(t, f, P, T0, dur)
    i_oot = np.where((np.abs(ph) > dur) & (np.abs(ph) < 2 * dur))[0][5]
    i_in = np.where(np.abs(ph) < 0.2 * dur)[0][5]
    for i in (i_oot, i_in):
        bad = f.copy()
        bad[i] -= 0.18
        assert abs(tv.sector_transit_snr(t, bad, P, T0, dur) / clean - 1) < 0.05
    # a bad cadence in transit must not fake a transit either
    flat = 1.0 + noise
    flat[i_in] -= 0.18
    assert abs(tv.sector_transit_snr(t, flat, P, T0, dur)) < 3
    # a deep transit is not clipped away
    deep = 1.0 + noise - np.where(in_tr, 0.2, 0.0)
    assert tv.sector_transit_snr(t, deep, P, T0, dur) > 1000


def test_di_edge_distance_and_sector_rejection():
    import triceratops_validation as tv
    from types import SimpleNamespace
    cfg = SimpleNamespace(di_min_snr=3.0, di_edge_px=1.0, di_min_lc_snr=3.0)
    # 10x10 cut-out whose pixel 0 is CCD column 434, row 143 (pixel edges
    # 433.5 ... 443.5): a fit at column 434.42 is 0.92 px from the edge
    assert abs(tv.di_edge_distance(434.42, 146.9, 434, 143, (10, 10)) - 0.92) < 1e-9
    assert abs(tv.di_edge_distance(4.5, 4.5, 0, 0, (10, 10)) - 5.0) < 1e-9
    assert tv.di_edge_distance(-0.11, 9.5, 0, 0, (10, 10)) == 0.0
    # usable sector
    assert tv.di_sector_reject_reason(24.0, 0.18, 4.7, 6.5, cfg) == ""
    # A: fit pinned at the edge, whatever its S/N
    assert "edge" in tv.di_sector_reject_reason(30.4, 2.4, 0.0, 4.8, cfg)
    # B: transit not seen in the sector's own light curve (S/N 8.6 is noise)
    assert "not detected" in tv.di_sector_reject_reason(8.6, 1.0, 4.0, -1.2, cfg)
    assert "not detected" in tv.di_sector_reject_reason(8.6, 1.0, 4.0, np.nan, cfg)
    # the old criteria still apply
    assert "S/N" in tv.di_sector_reject_reason(2.0, 0.5, 4.0, 6.0, cfg)
    assert "error" in tv.di_sector_reject_reason(9.0, np.nan, 4.0, 6.0, cfg)


def test_in_dir_restores_cwd(tmp_path):
    import os
    import triceratops_validation as tv
    old = os.getcwd()
    with tv._in_dir(str(tmp_path / "out")):
        open("x_gaia_background.csv", "w").write("a")
    assert os.getcwd() == old
    assert (tmp_path / "out" / "x_gaia_background.csv").exists()


def test_hot_jupiter_occultation_is_not_eb_evidence():
    import triceratops_validation as tv
    from types import SimpleNamespace
    cfg = SimpleNamespace(eb_veto_odd_even_sigma=3.0, eb_veto_planet_tmax=4000.0,
                          eb_veto_planet_depth_ratio=0.1)
    S = {"secondary": {"detected": True, "phase": 0.5, "depth_ppm": 340.0,
                       "companion_T_K": 3100.0}, "depth_ppm_adopted": 9500.0}
    assert tv.eb_evidence(S, cfg) == [] and S["eb_hints"]
    S = {"secondary": {"detected": True, "phase": 0.5, "depth_ppm": 3000.0,
                       "companion_T_K": 5200.0}, "depth_ppm_adopted": 9500.0}
    assert len(tv.eb_evidence(S, cfg)) == 1


def test_refine_ephemeris_not_fooled_by_a_wide_box():
    """WASP-18b regression: refine_ephemeris was given the transit-MASK
    duration (5 x T14); T0 wandered by hours and the trapezoid became 9 h
    long and 100 ppm deep.  The box duration is now chosen by S/N."""
    import numpy as np
    import triceratops_validation as tv
    rng = np.random.default_rng(7)
    P, T0, d, depth = 0.941452, 1354.4555, 1.9 / 24, 0.0106
    t = np.arange(1354.1, 1354.1 + 60, 2 / 1440)
    ph = (t - T0 + 0.5 * P) % P - 0.5 * P
    f = 1 + 3e-4 * rng.standard_normal(t.size)
    f[np.abs(ph) < 0.5 * d] -= depth
    e = np.full(t.size, 3e-4)
    for dur_in in (d, 5 * d, 0.1 * d):
        P2, T02, d2, dep2 = tv.refine_ephemeris(t, f, e, P, T0 + 0.02, dur_in,
                                                extra_durs=(d,))
        n = round((T02 - T0) / P)
        assert abs(T02 - n * P2 - T0) < 0.01
        assert 0.7 * d < d2 < 1.4 * d
        assert 0.8 * depth < dep2 < 1.2 * depth


def test_secondary_centre_not_pulled_by_a_phase_curve():
    # WASP-18 b-like: occultation at phase 0.5 on top of an asymmetric
    # phase curve; the box search alone peaked at 0.515-0.519
    rng = np.random.default_rng(7)
    P, T0, dur = 0.9414538, 1354.4545, 2.19 / 24
    t = np.arange(1354.0, 1354.0 + 60.0, 2 / 1440)
    ph = ((t - T0) / P) % 1.0
    f = 1.0 + 4e-4 * rng.standard_normal(t.size)
    f += 180e-6 * np.cos(4 * np.pi * ph) * -1          # ellipsoidal
    f += 150e-6 * np.sin(2 * np.pi * (ph - 0.15))      # asymmetric term
    occ = np.abs(ph - 0.5) < 0.5 * dur / P
    f[occ] -= 400e-6
    r = tv.secondary_eclipse_search(t, f, P, T0, dur, min_snr=7.0)
    assert r["detected"]
    assert abs(r["phase"] - 0.5) < 0.004, r["phase"]


def test_clean_cube_drops_scattered_light_but_keeps_the_transit():
    rng = np.random.default_rng(1)
    n = 2000
    t = np.linspace(0, 20, n)
    yy, xx = np.mgrid[0:10, 0:10]
    psf = 1e4 * np.exp(-((xx - 4.5) ** 2 + (yy - 4.5) ** 2) / 2.0)
    cube = np.repeat(psf[None], n, axis=0) + 80.0 + rng.normal(0, 3, (n, 10, 10))
    intr = (t % 2.0) < 0.1
    cube[intr] -= 0.01 * psf                       # 1 % transit
    bad = rng.choice(n, 100, replace=False)
    cube[bad] += rng.uniform(500, 3000, 100)[:, None, None]
    t2, c2 = tv._clean_cube(t, cube)
    kept = np.isin(t, t2)
    assert not kept[bad].any()
    assert kept[intr & ~np.isin(np.arange(n), bad)].all()


def test_tls_template_folded_on_its_own_ephemeris():
    # the TLS model is built with TLS's period; folding it on the refined
    # period over a long baseline shifted every per-transit mid-time
    # (WASP-18: +10 min, O-C rms 10 min)
    from types import SimpleNamespace
    rng = np.random.default_rng(2)
    P, T0, dur, depth = 0.9414538, 1354.4545, 1.9 / 24, 0.0106
    t = np.concatenate([np.arange(a, a + 25, 10 / 1440)
                        for a in (1354, 2100, 3200, 3900, 4150)])

    def model(tt, PP, TT):
        ph = (tt - TT + 0.5 * PP) % PP - 0.5 * PP
        return 1 - depth * np.clip((0.5 * dur - np.abs(ph)) / (0.1 * dur), 0, 1)
    f = model(t, P, T0) + 3e-4 * rng.standard_normal(t.size)
    e = np.full(t.size, 3e-4)
    Ptls, T0tls = P + 6e-6, T0 + 0.002
    res = SimpleNamespace(period=Ptls, T0=T0tls, duration=dur, depth=1 - depth,
                          model_lightcurve_time=t,
                          model_lightcurve_model=model(t, Ptls, T0tls))
    dt = tv.per_transit_depths(t, f, e, res, tv.Config(), P=P, T0=T0, dur=dur)
    assert abs(np.median(dt["dTc"]) * 1440) < 2.0
    assert np.std(dt["dTc"]) * 1440 < 6.0


def _mdwarf_fold(seed=3, noise=900e-6):
    rng = np.random.default_rng(seed)
    P, rp, b, aRs = 18.1522, 0.0571, 0.32, 59.2
    t = np.arange(-0.25, 0.25, 5 / 1440)
    f = tv.limb_darkened_lc(t, P, rp, aRs, b, 0.16, 0.43, exp_time=5 / 1440)
    return P, t, f + noise * rng.standard_normal(t.size)


def test_ld_fit_density_prior_pulls_to_the_catalogue_branch():
    P, t, f = _mdwarf_fold()
    cfg = tv.Config()
    rho_cat = 1.41 * 0.403 / 0.4106 ** 3          # L 279-94, TIC
    fit = tv.fit_limb_darkened(t, f, P, 2.36 / 24, 0.0036, cfg,
                               u_claret=(0.16, 0.43), exp_time=5 / 1440,
                               rho_prior=(rho_cat, 0.3))
    assert 1 / 3 < fit["rho_star_cgs"] / rho_cat < 3
    assert abs(fit["T14_h"] - 2.36) < 0.4


def test_ld_fit_refits_when_density_is_implausible():
    import types
    P, t, f = _mdwarf_fold()
    lc = types.SimpleNamespace(time=types.SimpleNamespace(value=t),
                               flux=types.SimpleNamespace(value=f))
    cfg = tv.Config()
    tp = np.repeat(t, 3)                           # >= 3 points per bin
    # a catalogue density 30x lower than the true one forces the refit
    star = dict(mass=0.403 / 30, rad=0.4106, u=(0.16, 0.43))
    fit = tv.fit_limb_darkened_lc(tp, lc, P, 2.36 / 24, 0.0036, star, [], cfg)
    assert "unconstrained_fit" in fit and fit.get("rho_prior")


def test_molusc_file_is_resampled_to_the_survival_fraction(tmp_path):
    import pandas as pd
    rng = np.random.default_rng(4)
    n_gen, n_kept = 10000, 3000
    a = 10 ** rng.uniform(-1, 3, n_kept)
    e = rng.uniform(0, 0.8, n_kept)
    df = pd.DataFrame({"mass ratio": rng.uniform(0.1, 1, n_kept), "period(days)": 1.0,
                       "semi-major axis(AU)": a, "cos_i": 0.0, "eccentricity": e,
                       "arg periastron": 0.0, "phase": 0.0})
    fn = tmp_path / "x_kept.csv"
    df.to_csv(fn, index=False)
    cfg = tv.Config(outdir=str(tmp_path))
    cfg.molusc_file, cfg.molusc_n, cfg.tri_N = str(fn), n_gen, 100000
    info = tv.prepare_molusc_for_triceratops(cfg, 123)
    n10 = int(np.sum(a * (1 - e) > 10))
    assert info["n_kept_10au"] == n10
    assert info["n_rows"] == round(100000 * n10 / n_gen)
    out = pd.read_csv(info["file"])
    assert len(out) == info["n_rows"] and (out["semi-major axis(AU)"]
                                           * (1 - out["eccentricity"]) > 10).all()
    # the prior no longer depends on how many companions MOLUSC generated
    cfg.molusc_multiplicity = 0.27
    assert tv.prepare_molusc_for_triceratops(cfg, 123)["n_rows"] == round(100000 * 0.27 * n10 / n_gen)
    cfg.molusc_n = None
    with pytest.raises(ValueError):
        tv.prepare_molusc_for_triceratops(cfg, 123)


def test_sectors_with_too_few_cadences_are_dropped(tmp_path):
    """An empty sector (target off the illuminated CCD area) is left out."""
    full = SimpleNamespace(sector=36, time=np.arange(500.0))
    empty = SimpleNamespace(sector=90, time=np.array([]))
    sparse = SimpleNamespace(sector=91, time=np.arange(20.0))
    logf = tmp_path / "log.txt"
    with open(logf, "w") as fh:
        kept = tv.drop_sparse_sectors([full, empty, sparse], 100, fh)
    assert [sd.sector for sd in kept] == [36]
    text = logf.read_text()
    assert "sector 90: only 0 usable cadences" in text
    assert "sector 91: only 20 usable cadences" in text


def test_combine_di_counts_only_sectors_that_resolve_the_star():
    """Open issue 9: a weak sector (large centroid error) can neither keep a
    neighbour in nor exclude it; only sectors that resolve it count."""
    import pandas as pd
    cfg = tv.Config(tic=1)
    rows = []
    # star 2 at 60": two good sectors exclude it, one noisy sector does not
    for sec, exc, res in [(1, True, True), (2, True, True), (3, False, False)]:
        rows.append(dict(sector=sec, ID=2, is_target=False, excluded=exc, resolves=res))
    # star 3: only an unresolving sector -> never dropped
    rows.append(dict(sector=1, ID=3, is_target=False, excluded=False, resolves=False))
    # star 4: a resolving sector keeps it in
    rows += [dict(sector=1, ID=4, is_target=False, excluded=True, resolves=True),
             dict(sector=2, ID=4, is_target=False, excluded=False, resolves=True)]
    tab = pd.DataFrame(rows)
    assert tv.combine_difference_imaging(tab, cfg) == [2]
    # older tables without 'resolves': every sector counts
    assert tv.combine_difference_imaging(tab.drop(columns="resolves"), cfg) == []


def test_pytransit_version_warning():
    """PyTransit >= 2.8 (only usable with a shim) clips eclipses with k > 1:
    a warning, not an error; 2.2.0 (the version triceratops 1.1 pins) none."""
    assert tv.pytransit_warnings("2.2.0") == []
    assert tv.pytransit_warnings("2.7.1") == []
    assert tv.pytransit_warnings("unknown") == []
    w = tv.pytransit_warnings("2.13.0")
    assert len(w) == 1 and "k > 1" in w[0] and "2.13.0" in w[0]
    assert tv.pytransit_warnings("2.8") and tv.pytransit_warnings("3.0.0")
