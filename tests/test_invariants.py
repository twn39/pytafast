"""
test_invariants.py — Mathematical invariant tests for algorithm correctness.

Complements TA-Lib / R TTR reference alignment tests by checking structural
mathematical properties that must hold across arbitrary synthetic inputs:

  1. Bounds, domains, and channel/envelope ordering
  2. Constant fixed points, translation equivariance/invariance, scale equivariance/invariance
  3. Cross-indicator algebraic and asymptotic identities
  4. Causality (no future leakage) and closed-form analytical solutions
  5. Wrapper equivalence (NumPy vs Pandas, sync vs aio, non-contiguous slices, immutability)
"""

import asyncio
import numpy as np
import pandas as pd
import pytest

import pytafast
from pytafast import MAType

EPS = 1e-9


def _make_ohlcv(seed: int, n: int = 200):
    """Generate well-formed strictly positive OHLCV bars with low <= open, close <= high."""
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(0.0005, 0.02, size=n)
    close = 100.0 * np.exp(np.cumsum(log_returns))
    spread_hi = rng.uniform(0.002, 0.03, size=n) * close
    spread_lo = rng.uniform(0.002, 0.03, size=n) * close
    high = close + spread_hi
    low = np.maximum(close - spread_lo, 1e-3)
    open_ = low + rng.uniform(0.05, 0.95, size=n) * (high - low)
    volume = rng.uniform(1e4, 1e6, size=n)
    return open_, high, low, close, volume


def _valid(*arrays):
    """Return boolean mask where all input arrays are non-NaN."""
    mask = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        mask &= ~np.isnan(a)
    return mask


def _assert_allclose_valid(a, b, rtol=1e-7, atol=1e-7, require_nonempty=True):
    """Assert identical NaN mask and close finite values."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    assert a_arr.shape == b_arr.shape
    np.testing.assert_array_equal(np.isnan(a_arr), np.isnan(b_arr))
    mask = ~np.isnan(a_arr)
    if require_nonempty:
        assert np.any(mask), "Expected at least one non-NaN value"
    if np.any(mask):
        np.testing.assert_allclose(a_arr[mask], b_arr[mask], rtol=rtol, atol=atol)


def _assert_in_range(arr, low=None, high=None, eps=EPS):
    vals = np.asarray(arr, dtype=np.float64)
    valid = vals[~np.isnan(vals)]
    assert len(valid) > 0, "Expected at least one non-NaN value"
    if low is not None:
        assert np.all(valid >= low - eps), f"Min {valid.min()} < {low}"
    if high is not None:
        assert np.all(valid <= high + eps), f"Max {valid.max()} > {high}"


def _as_tuple(res):
    return res if isinstance(res, tuple) else (res,)


@pytest.fixture(params=[7, 42, 123])
def ohlcv(request):
    return _make_ohlcv(request.param, n=220)


# ===========================================================================
# 1. Bounds, Domains, and Ordering
# ===========================================================================


class TestBoundsAndOrdering:
    def test_oscillators_0_to_100(self, ohlcv):
        _, h, low, c, v = ohlcv
        single_outputs = [
            pytafast.RSI(c, 14),
            pytafast.MFI(h, low, c, v, 14),
            pytafast.ADX(h, low, c, 14),
            pytafast.ADXR(h, low, c, 14),
            pytafast.DX(h, low, c, 14),
            pytafast.PLUS_DI(h, low, c, 14),
            pytafast.MINUS_DI(h, low, c, 14),
            pytafast.ULTOSC(h, low, c),
        ]
        for out in single_outputs:
            _assert_in_range(out, 0.0, 100.0)

        for pair in [
            pytafast.STOCH(h, low, c),
            pytafast.STOCHF(h, low, c),
            pytafast.STOCHRSI(c),
            pytafast.AROON(h, low, 14),
        ]:
            for out in pair:
                _assert_in_range(out, 0.0, 100.0)

    def test_oscillators_signed_and_unit_bounds(self, ohlcv):
        o, h, low, c, v = ohlcv
        _assert_in_range(pytafast.WILLR(h, low, c, 14), -100.0, 0.0)
        _assert_in_range(pytafast.CMO(c, 14), -100.0, 100.0)
        _assert_in_range(pytafast.AROONOSC(h, low, 14), -100.0, 100.0)

        smi, smi_sig = pytafast.SMI(h, low, c)
        _assert_in_range(smi, -100.0, 100.0)
        _assert_in_range(smi_sig, -100.0, 100.0)

        _assert_in_range(pytafast.CORREL(h, c, 20), -1.0, 1.0)
        _assert_in_range(pytafast.CLV(h, low, c), -1.0, 1.0)
        _assert_in_range(pytafast.CMF(h, low, c, v, 20), -1.0, 1.0)
        _assert_in_range(pytafast.BOP(o, h, low, c), -1.0, 1.0)

        sine, leadsine = pytafast.HT_SINE(c)
        _assert_in_range(sine, -1.0, 1.0)
        _assert_in_range(leadsine, -1.0, 1.0)

    def test_non_negative_and_vhf_triangle_inequality(self, ohlcv):
        _, h, low, c, _ = ohlcv
        for out in [
            pytafast.ATR(h, low, c, 14),
            pytafast.NATR(h, low, c, 14),
            pytafast.TRANGE(h, low, c),
            pytafast.STDDEV(c, 14),
            pytafast.VAR(c, 14),
            pytafast.AVGDEV(c, 14),
            pytafast.PLUS_DM(h, low, 14),
            pytafast.MINUS_DM(h, low, 14),
            pytafast.SNR(h, low, c, 14),
            pytafast.HT_DCPERIOD(c),
        ]:
            _assert_in_range(out, low=0.0)

        # By the triangle inequality, max(c) - min(c) <= sum(|diff(c)|), so VHF in [0, 1].
        _assert_in_range(pytafast.VHF(c, 28), 0.0, 1.0)

    def test_discrete_domain_indicators(self, ohlcv):
        o, h, low, c, _ = ohlcv
        allowed_cdl = {-200, -100, 0, 100, 200}
        cdl_names = [n for n in pytafast.__all__ if n.startswith("CDL")]
        assert len(cdl_names) == 61
        for name in cdl_names:
            out = getattr(pytafast, name)(o, h, low, c)
            assert set(np.unique(out)).issubset(allowed_cdl), (
                f"{name} produced {np.unique(out)}"
            )

        tm = pytafast.HT_TRENDMODE(c)
        assert set(np.unique(tm[~np.isnan(tm)])).issubset({0, 1})

    def test_minmaxindex_validity(self, ohlcv):
        _, _, _, c, _ = ohlcv
        n = 15
        mn, mx = pytafast.MINMAX(c, n)
        min_idx, max_idx = pytafast.MINMAXINDEX(c, n)
        for t in range(n - 1, len(c)):
            mi = int(min_idx[t])
            ma = int(max_idx[t])
            assert t - n + 1 <= mi <= t
            assert t - n + 1 <= ma <= t
            assert c[mi] == pytest.approx(mn[t])
            assert c[ma] == pytest.approx(mx[t])

    def test_channel_and_envelope_ordering(self, ohlcv):
        o, h, low, c, v = ohlcv
        for upper, mid, lower in [
            pytafast.BBANDS(c, timeperiod=20, nbdevup=2.0, nbdevdn=2.0),
            pytafast.DonchianChannel(h, low, timeperiod=14),
            pytafast.keltnerChannels(h, low, c, timeperiod=20, atr_mult=2.0),
        ]:
            m = _valid(upper, mid, lower)
            assert np.any(m)
            assert np.all(upper[m] >= mid[m] - EPS)
            assert np.all(mid[m] >= lower[m] - EPS)

        # Donchian channel strictly contains current high and low.
        dc_u, _, dc_l = pytafast.DonchianChannel(h, low, timeperiod=14)
        m = _valid(dc_u, dc_l)
        assert np.all(dc_u[m] >= h[m] - EPS)
        assert np.all(dc_l[m] <= low[m] + EPS)

        # Convex-weighted windowed MAs lie within rolling [MIN, MAX].
        n = 14
        rmin = pytafast.MIN(c, n)
        rmax = pytafast.MAX(c, n)
        for ma_out in [
            pytafast.SMA(c, n),
            pytafast.WMA(c, n),
            pytafast.TRIMA(c, n),
            pytafast.ALMA(c, n, offset=0.85, sigma=6.0),
            pytafast.MIDPOINT(c, n),
        ]:
            m = _valid(ma_out, rmin, rmax)
            assert np.all(ma_out[m] >= rmin[m] - EPS)
            assert np.all(ma_out[m] <= rmax[m] + EPS)

        # Infinite-impulse convex MAs lie within global [min(c), max(c)].
        c_min, c_max = c.min(), c.max()
        mama, fama = pytafast.MAMA(c)
        for ma_out in [
            pytafast.EMA(c, 14),
            pytafast.KAMA(c, 14),
            pytafast.EVWMA(c, v, 14),
            mama,
            fama,
        ]:
            _assert_in_range(ma_out, c_min, c_max)

        # Price transforms lie within [low, high].
        for pt in [
            pytafast.AVGPRICE(o, h, low, c),
            pytafast.MEDPRICE(h, low),
            pytafast.TYPPRICE(h, low, c),
            pytafast.WCLPRICE(h, low, c),
        ]:
            assert np.all(pt >= low - EPS)
            assert np.all(pt <= h + EPS)

    @pytest.mark.parametrize("percent,change", [(True, 5.0), (False, 5.0)])
    def test_zigzag_invariants(self, ohlcv, percent, change):
        _, h, low, _, _ = ohlcv
        zz = pytafast.ZIGZAG(h, low, change=change, percent=percent)
        assert not np.any(np.isnan(zz))
        assert zz[0] == pytest.approx((h[0] + low[0]) / 2.0)
        _assert_in_range(zz, low.min(), h.max())

        # Every interior turning point (slope sign change) must touch high or low
        # and adjacent turning points must satisfy the reversal threshold.
        diffs = np.diff(zz)
        signs = np.sign(diffs)
        pivots = [
            i
            for i in range(1, len(zz) - 1)
            if signs[i - 1] != 0 and signs[i] != 0 and signs[i - 1] != signs[i]
        ]
        for idx in pivots:
            if signs[idx - 1] > 0:
                assert zz[idx] == pytest.approx(h[idx])
            else:
                assert zz[idx] == pytest.approx(low[idx])
        for p0, p1 in zip(pivots, pivots[1:]):
            if percent:
                ratio = max(zz[p0], zz[p1]) / min(zz[p0], zz[p1])
                assert (ratio - 1.0) * 100.0 >= change - 1e-6
            else:
                assert abs(zz[p1] - zz[p0]) >= change - 1e-6


# ===========================================================================
# 2. Constant Fixed Points, Translation & Scale Equivariance / Invariance
# ===========================================================================


class TestAffineAndScaleInvariants:
    def test_constant_fixed_point(self):
        c_val = 42.5
        n = 120
        x = np.full(n, c_val, dtype=np.float64)
        v = np.full(n, 1000.0, dtype=np.float64)

        single_fixed = [
            pytafast.SMA(x, 10),
            pytafast.EMA(x, 10),
            pytafast.WMA(x, 10),
            pytafast.DEMA(x, 10),
            pytafast.TEMA(x, 10),
            pytafast.TRIMA(x, 10),
            pytafast.KAMA(x, 10),
            pytafast.T3(x, 5),
            pytafast.ALMA(x, 9),
            pytafast.HMA(x, 16),
            pytafast.ZLEMA(x, 10),
            pytafast.EVWMA(x, v, 10),
            pytafast.MIDPOINT(x, 10),
            pytafast.LINEARREG(x, 10),
            pytafast.TSF(x, 10),
            pytafast.HT_TRENDLINE(x),
            pytafast.ZIGZAG(x, x, change=5.0, percent=True),
        ]
        for out in single_fixed:
            valid = out[~np.isnan(out)]
            assert len(valid) > 0
            np.testing.assert_allclose(valid, c_val, rtol=1e-7, atol=1e-7)

        # TA-Lib MAMA/FAMA zero-initialize internal state during warmup, so they
        # converge geometrically to c_val rather than hitting it on the first valid bar.
        mama, fama = pytafast.MAMA(x)
        for out in (mama, fama):
            valid = out[~np.isnan(out)]
            assert len(valid) > 30
            np.testing.assert_allclose(valid[-30:], c_val, rtol=1e-7, atol=1e-7)

        for ema in pytafast.GMMA(x):
            np.testing.assert_allclose(ema[~np.isnan(ema)], c_val, rtol=1e-7, atol=1e-7)

        for channel in [
            pytafast.BBANDS(x, 10),
            pytafast.DonchianChannel(x, x, 10),
            pytafast.keltnerChannels(x, x, x, 10),
        ]:
            for band in channel:
                np.testing.assert_allclose(
                    band[~np.isnan(band)], c_val, rtol=1e-7, atol=1e-7
                )

    def test_translation_equivariance(self, ohlcv):
        o, h, low, c, v = ohlcv
        shift = 500.0

        single_fns = [
            lambda x: pytafast.SMA(x, 14),
            lambda x: pytafast.EMA(x, 14),
            lambda x: pytafast.WMA(x, 14),
            lambda x: pytafast.DEMA(x, 14),
            lambda x: pytafast.TEMA(x, 14),
            lambda x: pytafast.TRIMA(x, 14),
            lambda x: pytafast.KAMA(x, 14),
            lambda x: pytafast.T3(x, 5),
            lambda x: pytafast.ALMA(x, 9),
            lambda x: pytafast.HMA(x, 16),
            lambda x: pytafast.ZLEMA(x, 14),
            lambda x: pytafast.EVWMA(x, v, 14),
            lambda x: pytafast.MIDPOINT(x, 14),
            lambda x: pytafast.LINEARREG(x, 14),
            lambda x: pytafast.LINEARREG_INTERCEPT(x, 14),
            lambda x: pytafast.TSF(x, 14),
            lambda x: pytafast.MAX(x, 14),
            lambda x: pytafast.MIN(x, 14),
        ]
        for fn in single_fns:
            _assert_allclose_valid(fn(c + shift), fn(c) + shift, rtol=1e-6, atol=1e-6)

        # Multi-input price / channel / overlay translation equivariance.
        _assert_allclose_valid(
            pytafast.AVGPRICE(o + shift, h + shift, low + shift, c + shift),
            pytafast.AVGPRICE(o, h, low, c) + shift,
        )
        _assert_allclose_valid(
            pytafast.MEDPRICE(h + shift, low + shift),
            pytafast.MEDPRICE(h, low) + shift,
        )
        _assert_allclose_valid(
            pytafast.TYPPRICE(h + shift, low + shift, c + shift),
            pytafast.TYPPRICE(h, low, c) + shift,
        )
        _assert_allclose_valid(
            pytafast.WCLPRICE(h + shift, low + shift, c + shift),
            pytafast.WCLPRICE(h, low, c) + shift,
        )
        _assert_allclose_valid(
            pytafast.MIDPRICE(h + shift, low + shift, 14),
            pytafast.MIDPRICE(h, low, 14) + shift,
        )
        _assert_allclose_valid(
            pytafast.SAR(h + shift, low + shift),
            pytafast.SAR(h, low) + shift,
            rtol=1e-6,
            atol=1e-6,
        )
        _assert_allclose_valid(
            pytafast.ZIGZAG(h + shift, low + shift, change=5.0, percent=False),
            pytafast.ZIGZAG(h, low, change=5.0, percent=False) + shift,
            rtol=1e-6,
            atol=1e-6,
        )

        for a_tup, b_tup in [
            (pytafast.BBANDS(c + shift, 20), pytafast.BBANDS(c, 20)),
            (
                pytafast.DonchianChannel(h + shift, low + shift, 14),
                pytafast.DonchianChannel(h, low, 14),
            ),
            (
                pytafast.keltnerChannels(h + shift, low + shift, c + shift, 20),
                pytafast.keltnerChannels(h, low, c, 20),
            ),
        ]:
            for a_band, b_band in zip(a_tup, b_tup):
                _assert_allclose_valid(a_band, b_band + shift, rtol=1e-6, atol=1e-6)

    def test_translation_invariance(self, ohlcv):
        o, h, low, c, v = ohlcv
        shift = 500.0
        o_s, h_s, l_s, c_s = o + shift, h + shift, low + shift, c + shift

        pairs = [
            (pytafast.MOM(c_s, 10), pytafast.MOM(c, 10)),
            (pytafast.STDDEV(c_s, 14), pytafast.STDDEV(c, 14)),
            (pytafast.VAR(c_s, 14), pytafast.VAR(c, 14)),
            (pytafast.AVGDEV(c_s, 14), pytafast.AVGDEV(c, 14)),
            (pytafast.ATR(h_s, l_s, c_s, 14), pytafast.ATR(h, low, c, 14)),
            (pytafast.TRANGE(h_s, l_s, c_s), pytafast.TRANGE(h, low, c)),
            (pytafast.LINEARREG_SLOPE(c_s, 14), pytafast.LINEARREG_SLOPE(c, 14)),
            (pytafast.LINEARREG_ANGLE(c_s, 14), pytafast.LINEARREG_ANGLE(c, 14)),
            (pytafast.CORREL(h_s, c_s, 20), pytafast.CORREL(h, c, 20)),
            (pytafast.RSI(c_s, 14), pytafast.RSI(c, 14)),
            (pytafast.CMO(c_s, 14), pytafast.CMO(c, 14)),
            (pytafast.ADX(h_s, l_s, c_s, 14), pytafast.ADX(h, low, c, 14)),
            (pytafast.WILLR(h_s, l_s, c_s, 14), pytafast.WILLR(h, low, c, 14)),
            (pytafast.CCI(h_s, l_s, c_s, 14), pytafast.CCI(h, low, c, 14)),
            (pytafast.BOP(o_s, h_s, l_s, c_s), pytafast.BOP(o, h, low, c)),
            (pytafast.CLV(h_s, l_s, c_s), pytafast.CLV(h, low, c)),
            (pytafast.CMF(h_s, l_s, c_s, v, 20), pytafast.CMF(h, low, c, v, 20)),
            (pytafast.CHV(h_s, l_s, 10), pytafast.CHV(h, low, 10)),
            (pytafast.DPO(c_s, 10), pytafast.DPO(c, 10)),
            (pytafast.VHF(c_s, 28), pytafast.VHF(c, 28)),
            (pytafast.SNR(h_s, l_s, c_s, 14), pytafast.SNR(h, low, c, 14)),
            (pytafast.APO(c_s), pytafast.APO(c)),
            (pytafast.MACD(c_s), pytafast.MACD(c)),
            (pytafast.STOCH(h_s, l_s, c_s), pytafast.STOCH(h, low, c)),
            (pytafast.SMI(h_s, l_s, c_s), pytafast.SMI(h, low, c)),
            (pytafast.EMV(h_s, l_s, v, 9), pytafast.EMV(h, low, v, 9)),
        ]
        for a, b in pairs:
            for a_i, b_i in zip(_as_tuple(a), _as_tuple(b)):
                _assert_allclose_valid(a_i, b_i, rtol=1e-5, atol=1e-5)

    def test_positive_homogeneity_scale_equivariance(self, ohlcv):
        _, h, low, c, v = ohlcv
        alpha = 3.5
        h_a, l_a, c_a = alpha * h, alpha * low, alpha * c

        linear_pairs = [
            (pytafast.SMA(c_a, 14), pytafast.SMA(c, 14)),
            (pytafast.EMA(c_a, 14), pytafast.EMA(c, 14)),
            (pytafast.WMA(c_a, 14), pytafast.WMA(c, 14)),
            (pytafast.DEMA(c_a, 14), pytafast.DEMA(c, 14)),
            (pytafast.TEMA(c_a, 14), pytafast.TEMA(c, 14)),
            (pytafast.TRIMA(c_a, 14), pytafast.TRIMA(c, 14)),
            (pytafast.KAMA(c_a, 14), pytafast.KAMA(c, 14)),
            (pytafast.T3(c_a, 5), pytafast.T3(c, 5)),
            (pytafast.ALMA(c_a, 9), pytafast.ALMA(c, 9)),
            (pytafast.HMA(c_a, 16), pytafast.HMA(c, 16)),
            (pytafast.ZLEMA(c_a, 14), pytafast.ZLEMA(c, 14)),
            (pytafast.EVWMA(c_a, v, 14), pytafast.EVWMA(c, v, 14)),
            (pytafast.MIDPOINT(c_a, 14), pytafast.MIDPOINT(c, 14)),
            (pytafast.MAMA(c_a), pytafast.MAMA(c)),
            (pytafast.HT_TRENDLINE(c_a), pytafast.HT_TRENDLINE(c)),
            (pytafast.LINEARREG(c_a, 14), pytafast.LINEARREG(c, 14)),
            (pytafast.LINEARREG_SLOPE(c_a, 14), pytafast.LINEARREG_SLOPE(c, 14)),
            (
                pytafast.LINEARREG_INTERCEPT(c_a, 14),
                pytafast.LINEARREG_INTERCEPT(c, 14),
            ),
            (pytafast.TSF(c_a, 14), pytafast.TSF(c, 14)),
            (pytafast.ATR(h_a, l_a, c_a, 14), pytafast.ATR(h, low, c, 14)),
            (pytafast.TRANGE(h_a, l_a, c_a), pytafast.TRANGE(h, low, c)),
            (pytafast.STDDEV(c_a, 14), pytafast.STDDEV(c, 14)),
            (pytafast.AVGDEV(c_a, 14), pytafast.AVGDEV(c, 14)),
            (pytafast.MOM(c_a, 10), pytafast.MOM(c, 10)),
            (pytafast.MACD(c_a), pytafast.MACD(c)),
            (pytafast.APO(c_a), pytafast.APO(c)),
            (pytafast.DPO(c_a, 10), pytafast.DPO(c, 10)),
            (
                pytafast.ZIGZAG(h_a, l_a, change=5.0, percent=True),
                pytafast.ZIGZAG(h, low, change=5.0, percent=True),
            ),
            (
                pytafast.ZIGZAG(h_a, l_a, change=5.0 * alpha, percent=False),
                pytafast.ZIGZAG(h, low, change=5.0, percent=False),
            ),
        ]
        for a, b in linear_pairs:
            for a_i, b_i in zip(_as_tuple(a), _as_tuple(b)):
                _assert_allclose_valid(a_i, alpha * b_i, rtol=1e-6, atol=1e-6)

        # Variance scales quadratically.
        _assert_allclose_valid(
            pytafast.VAR(c_a, 14),
            (alpha**2) * pytafast.VAR(c, 14),
            rtol=1e-6,
            atol=1e-6,
        )

        # Volume-linear indicators scale linearly with volume.
        for a_v, b_v in [
            (pytafast.OBV(c, alpha * v), pytafast.OBV(c, v)),
            (pytafast.AD(h, low, c, alpha * v), pytafast.AD(h, low, c, v)),
            (pytafast.ADOSC(h, low, c, alpha * v), pytafast.ADOSC(h, low, c, v)),
        ]:
            _assert_allclose_valid(a_v, alpha * b_v, rtol=1e-6, atol=1e-6)

    def test_scale_invariance(self, ohlcv):
        o, h, low, c, v = ohlcv
        alpha = 7.25
        o_a, h_a, l_a, c_a, v_a = (
            alpha * o,
            alpha * h,
            alpha * low,
            alpha * c,
            alpha * v,
        )

        price_scale_invariant = [
            (pytafast.RSI(c_a, 14), pytafast.RSI(c, 14)),
            (pytafast.CMO(c_a, 14), pytafast.CMO(c, 14)),
            (pytafast.MFI(h_a, l_a, c_a, v, 14), pytafast.MFI(h, low, c, v, 14)),
            (pytafast.STOCH(h_a, l_a, c_a), pytafast.STOCH(h, low, c)),
            (pytafast.STOCHF(h_a, l_a, c_a), pytafast.STOCHF(h, low, c)),
            (pytafast.STOCHRSI(c_a), pytafast.STOCHRSI(c)),
            (pytafast.WILLR(h_a, l_a, c_a, 14), pytafast.WILLR(h, low, c, 14)),
            (pytafast.ADX(h_a, l_a, c_a, 14), pytafast.ADX(h, low, c, 14)),
            (pytafast.ADXR(h_a, l_a, c_a, 14), pytafast.ADXR(h, low, c, 14)),
            (pytafast.DX(h_a, l_a, c_a, 14), pytafast.DX(h, low, c, 14)),
            (pytafast.PLUS_DI(h_a, l_a, c_a, 14), pytafast.PLUS_DI(h, low, c, 14)),
            (pytafast.MINUS_DI(h_a, l_a, c_a, 14), pytafast.MINUS_DI(h, low, c, 14)),
            (pytafast.CCI(h_a, l_a, c_a, 14), pytafast.CCI(h, low, c, 14)),
            (pytafast.ROC(c_a, 10), pytafast.ROC(c, 10)),
            (pytafast.ROCP(c_a, 10), pytafast.ROCP(c, 10)),
            (pytafast.ROCR(c_a, 10), pytafast.ROCR(c, 10)),
            (pytafast.ROCR100(c_a, 10), pytafast.ROCR100(c, 10)),
            (pytafast.PPO(c_a), pytafast.PPO(c)),
            (pytafast.TRIX(c_a, 14), pytafast.TRIX(c, 14)),
            (pytafast.NATR(h_a, l_a, c_a, 14), pytafast.NATR(h, low, c, 14)),
            (pytafast.AROON(h_a, l_a, 14), pytafast.AROON(h, low, 14)),
            (pytafast.AROONOSC(h_a, l_a, 14), pytafast.AROONOSC(h, low, 14)),
            (pytafast.ULTOSC(h_a, l_a, c_a), pytafast.ULTOSC(h, low, c)),
            (pytafast.BOP(o_a, h_a, l_a, c_a), pytafast.BOP(o, h, low, c)),
            (pytafast.CORREL(h_a, c_a, 20), pytafast.CORREL(h, c, 20)),
            (pytafast.BETA(h_a, c_a, 10), pytafast.BETA(h, c, 10)),
            (pytafast.CLV(h_a, l_a, c_a), pytafast.CLV(h, low, c)),
            (pytafast.CMF(h_a, l_a, c_a, v, 20), pytafast.CMF(h, low, c, v, 20)),
            (pytafast.CHV(h_a, l_a, 10), pytafast.CHV(h, low, 10)),
            (pytafast.VHF(c_a, 28), pytafast.VHF(c, 28)),
            (pytafast.SNR(h_a, l_a, c_a, 14), pytafast.SNR(h, low, c, 14)),
            (pytafast.SMI(h_a, l_a, c_a), pytafast.SMI(h, low, c)),
            (pytafast.KST(c_a), pytafast.KST(c)),
            # Volume-scale invariant indicators:
            (pytafast.EVWMA(c, v_a, 14), pytafast.EVWMA(c, v, 14)),
            (pytafast.MFI(h, low, c, v_a, 14), pytafast.MFI(h, low, c, v, 14)),
            (pytafast.CMF(h, low, c, v_a, 20), pytafast.CMF(h, low, c, v, 20)),
        ]
        for a, b in price_scale_invariant:
            for a_i, b_i in zip(_as_tuple(a), _as_tuple(b)):
                _assert_allclose_valid(a_i, b_i, rtol=1e-6, atol=1e-6)


# ===========================================================================
# 3. Cross-Indicator Algebraic & Asymptotic Identities
# ===========================================================================


class TestAlgebraicIdentities:
    def test_statistics_and_overlap_identities(self, ohlcv):
        o, h, low, c, _ = ohlcv
        n = 14

        _assert_allclose_valid(pytafast.VAR(c, n), pytafast.STDDEV(c, n) ** 2)
        _assert_allclose_valid(pytafast.SMA(c, n), pytafast.SUM(c, n) / n)

        mn, mx = pytafast.MINMAX(c, n)
        _assert_allclose_valid(mn, pytafast.MIN(c, n))
        _assert_allclose_valid(mx, pytafast.MAX(c, n))
        _assert_allclose_valid(pytafast.MIDPOINT(c, n), (mn + mx) / 2.0)

        dc_u, dc_m, dc_l = pytafast.DonchianChannel(h, low, n)
        _assert_allclose_valid(dc_m, (dc_u + dc_l) / 2.0)
        _assert_allclose_valid(dc_m, pytafast.MIDPRICE(h, low, n))

        # Price transform exact formulas.
        _assert_allclose_valid(pytafast.AVGPRICE(o, h, low, c), (o + h + low + c) / 4.0)
        _assert_allclose_valid(pytafast.MEDPRICE(h, low), (h + low) / 2.0)
        _assert_allclose_valid(pytafast.TYPPRICE(h, low, c), (h + low + c) / 3.0)
        _assert_allclose_valid(pytafast.WCLPRICE(h, low, c), (h + low + 2.0 * c) / 4.0)

        # BBANDS vs SMA and STDDEV.
        up, mid, lo = pytafast.BBANDS(
            c, timeperiod=20, nbdevup=2.5, nbdevdn=1.5, matype=MAType.SMA
        )
        std = pytafast.STDDEV(c, 20)
        _assert_allclose_valid(mid, pytafast.SMA(c, 20))
        _assert_allclose_valid(up - mid, 2.5 * std)
        _assert_allclose_valid(mid - lo, 1.5 * std)

        # Keltner channels vs EMA(TYPPRICE) and ATR.
        kc_u, kc_m, kc_l = pytafast.keltnerChannels(
            h, low, c, timeperiod=20, atr_mult=1.75
        )
        atr = pytafast.ATR(h, low, c, 20)
        _assert_allclose_valid(kc_m, pytafast.EMA(pytafast.TYPPRICE(h, low, c), 20))
        m = _valid(kc_u, kc_m, kc_l, atr)
        np.testing.assert_allclose(
            (kc_u - kc_m)[m], 1.75 * atr[m], rtol=1e-7, atol=1e-7
        )
        np.testing.assert_allclose(
            (kc_m - kc_l)[m], 1.75 * atr[m], rtol=1e-7, atol=1e-7
        )

        # Linear regression identities.
        lr = pytafast.LINEARREG(c, n)
        intercept = pytafast.LINEARREG_INTERCEPT(c, n)
        slope = pytafast.LINEARREG_SLOPE(c, n)
        angle = pytafast.LINEARREG_ANGLE(c, n)
        tsf = pytafast.TSF(c, n)
        _assert_allclose_valid(lr, intercept + slope * (n - 1))
        _assert_allclose_valid(tsf, lr + slope)
        _assert_allclose_valid(angle, np.degrees(np.arctan(slope)))

        # Correlation symmetry & self-correlation.
        _assert_allclose_valid(pytafast.CORREL(h, c, 20), pytafast.CORREL(c, h, 20))
        _assert_allclose_valid(
            pytafast.CORREL(c, c, 20),
            np.where(np.isnan(pytafast.CORREL(c, c, 20)), np.nan, 1.0),
        )
        _assert_allclose_valid(
            pytafast.CORREL(c, -c, 20),
            np.where(np.isnan(pytafast.CORREL(c, -c, 20)), np.nan, -1.0),
        )

    def test_momentum_volatility_volume_identities(self, ohlcv):
        _, h, low, c, v = ohlcv

        # MACD histogram identity across MACD variants.
        for macd, sig, hist in [
            pytafast.MACD(c),
            pytafast.MACDFIX(c),
            pytafast.MACDEXT(c),
        ]:
            m = _valid(macd, sig, hist)
            np.testing.assert_allclose(hist[m], (macd - sig)[m], rtol=1e-7, atol=1e-7)

        # APO / PPO with SMA.
        sma12 = pytafast.SMA(c, 12)
        sma26 = pytafast.SMA(c, 26)
        _assert_allclose_valid(
            pytafast.APO(c, 12, 26, matype=MAType.SMA), sma12 - sma26
        )
        _assert_allclose_valid(
            pytafast.PPO(c, 12, 26, matype=MAType.SMA), 100.0 * (sma12 - sma26) / sma26
        )

        # AROONOSC == aroonup - aroondown.
        adn, aup = pytafast.AROON(h, low, 14)
        _assert_allclose_valid(pytafast.AROONOSC(h, low, 14), aup - adn)

        # NATR == 100 * ATR / close.
        _assert_allclose_valid(
            pytafast.NATR(h, low, c, 14), 100.0 * pytafast.ATR(h, low, c, 14) / c
        )

        # ROC family identities.
        roc = pytafast.ROC(c, 10)
        rocp = pytafast.ROCP(c, 10)
        rocr = pytafast.ROCR(c, 10)
        rocr100 = pytafast.ROCR100(c, 10)
        _assert_allclose_valid(roc, 100.0 * rocp)
        _assert_allclose_valid(rocr, 1.0 + rocp)
        _assert_allclose_valid(rocr100, 100.0 * rocr)

        # MOM exact lag difference.
        mom = pytafast.MOM(c, 10)
        np.testing.assert_allclose(mom[10:], c[10:] - c[:-10], rtol=1e-12, atol=1e-12)

        # AD cumulative step == CLV * volume.
        ad = pytafast.AD(h, low, c, v)
        clv = pytafast.CLV(h, low, c)
        np.testing.assert_allclose(np.diff(ad), (clv * v)[1:], rtol=1e-7, atol=1e-7)

        # OBV step == sign(diff(close)) * volume.
        obv = pytafast.OBV(c, v)
        expected_step = np.sign(np.diff(c)) * v[1:]
        np.testing.assert_allclose(np.diff(obv), expected_step, rtol=1e-7, atol=1e-7)

    def test_generic_ma_and_custom_asymptotics(self, ohlcv):
        _, _, _, c, _ = ohlcv
        ma_dispatch = [
            (MAType.SMA, pytafast.SMA),
            (MAType.EMA, pytafast.EMA),
            (MAType.WMA, pytafast.WMA),
            (MAType.DEMA, pytafast.DEMA),
            (MAType.TEMA, pytafast.TEMA),
            (MAType.TRIMA, pytafast.TRIMA),
            (MAType.KAMA, pytafast.KAMA),
            (MAType.T3, lambda x, n: pytafast.T3(x, n)),
        ]
        for matype, fn in ma_dispatch:
            _assert_allclose_valid(pytafast.MA(c, 10, matype=matype), fn(c, 10))
            _assert_allclose_valid(
                pytafast.MA(c, 10, matype=int(matype.value)), fn(c, 10)
            )

        # MAType enum and integer value must agree across all matype-taking functions.
        for a_i, b_i in zip(
            pytafast.MACDEXT(c, 12, MAType.EMA, 26, MAType.EMA, 9, MAType.EMA),
            pytafast.MACDEXT(c, 12, 1, 26, 1, 9, 1),
        ):
            _assert_allclose_valid(a_i, b_i, rtol=0.0, atol=0.0)
        for a_i, b_i in zip(
            pytafast.STOCHRSI(c, 14, 5, 3, MAType.EMA),
            pytafast.STOCHRSI(c, 14, 5, 3, 1),
        ):
            _assert_allclose_valid(a_i, b_i, rtol=0.0, atol=0.0)

        # GMMA matches its 12 constituent EMAs.
        gmma_periods = [3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60]
        gmma = pytafast.GMMA(c)
        assert len(gmma) == len(gmma_periods)
        for out, p in zip(gmma, gmma_periods):
            _assert_allclose_valid(out, pytafast.EMA(c, p))

        # ALMA with sigma -> infinity has uniform Gaussian weights -> converges to SMA.
        _assert_allclose_valid(
            pytafast.ALMA(c, timeperiod=12, offset=0.5, sigma=1e-6),
            pytafast.SMA(c, 12),
            rtol=1e-10,
            atol=1e-10,
        )

        # EVWMA with constant positive volume satisfies out[t] = ((n-1)*out[t-1] + c[t]) / n.
        n = 15
        const_v = np.full_like(c, 500.0)
        ev = pytafast.EVWMA(c, const_v, timeperiod=n)
        expected = np.full_like(c, np.nan)
        expected[n - 1] = c[n - 1]
        for t in range(n, len(c)):
            expected[t] = ((n - 1) * expected[t - 1] + c[t]) / n
        _assert_allclose_valid(ev, expected, rtol=1e-12, atol=1e-12)

    def test_math_operator_and_transform_identities(self):
        rng = np.random.default_rng(99)
        a = rng.uniform(-2.0, 2.0, 100)
        b = rng.uniform(0.5, 3.0, 100)
        pos = rng.uniform(0.1, 10.0, 100)
        unit = rng.uniform(-0.95, 0.95, 100)

        _assert_allclose_valid(
            pytafast.SUB(pytafast.ADD(a, b), b), a, rtol=1e-12, atol=1e-12
        )
        _assert_allclose_valid(
            pytafast.DIV(pytafast.MULT(a, b), b), a, rtol=1e-12, atol=1e-12
        )

        _assert_allclose_valid(
            pytafast.ADD(pytafast.SIN(a) ** 2, pytafast.COS(a) ** 2), np.ones_like(a)
        )
        _assert_allclose_valid(
            pytafast.SUB(pytafast.COSH(a) ** 2, pytafast.SINH(a) ** 2), np.ones_like(a)
        )
        _assert_allclose_valid(pytafast.LN(pytafast.EXP(a)), a)
        _assert_allclose_valid(pytafast.EXP(pytafast.LN(pos)), pos)
        _assert_allclose_valid(10.0 ** pytafast.LOG10(pos), pos)
        _assert_allclose_valid(pytafast.SQRT(pos) ** 2, pos)
        _assert_allclose_valid(pytafast.SIN(pytafast.ASIN(unit)), unit)
        _assert_allclose_valid(pytafast.COS(pytafast.ACOS(unit)), unit)
        _assert_allclose_valid(pytafast.TAN(pytafast.ATAN(a)), a)
        _assert_allclose_valid(
            pytafast.TANH(a), pytafast.DIV(pytafast.SINH(a), pytafast.COSH(a))
        )

        fl = pytafast.FLOOR(a)
        ce = pytafast.CEIL(a)
        assert np.all(fl <= a)
        assert np.all(a <= ce)
        assert np.all((ce - fl) <= 1.0)


# ===========================================================================
# 4. Causality (No Future Leakage) & Closed-Form Analytical Solutions
# ===========================================================================


class TestCausalityAndClosedForm:
    def test_causality_no_future_leakage(self):
        o, h, low, c, v = _make_ohlcv(2026, n=180)
        cutoff = 120

        o2, h2, l2, c2, v2 = (arr.copy() for arr in (o, h, low, c, v))
        o2[cutoff + 1 :] = o2[cutoff + 1 :] * 4.0 + 250.0
        h2[cutoff + 1 :] = h2[cutoff + 1 :] * 4.0 + 250.0
        l2[cutoff + 1 :] = l2[cutoff + 1 :] * 4.0 + 250.0
        c2[cutoff + 1 :] = c2[cutoff + 1 :] * 4.0 + 250.0
        v2[cutoff + 1 :] = v2[cutoff + 1 :] * 9.0 + 1e5

        causal_calls = [
            # Custom C++ & R-migrated causal indicators
            ("ALMA", lambda o, h, l, c, v: pytafast.ALMA(c, 9)),
            ("EVWMA", lambda o, h, l, c, v: pytafast.EVWMA(c, v, 14)),
            ("ZLEMA", lambda o, h, l, c, v: pytafast.ZLEMA(c, 14)),
            ("HMA", lambda o, h, l, c, v: pytafast.HMA(c, 16)),
            (
                "DonchianChannel",
                lambda o, h, l, c, v: pytafast.DonchianChannel(h, l, 10),
            ),
            ("GMMA", lambda o, h, l, c, v: pytafast.GMMA(c)),
            ("KST", lambda o, h, l, c, v: pytafast.KST(c)),
            (
                "keltnerChannels",
                lambda o, h, l, c, v: pytafast.keltnerChannels(h, l, c, 14),
            ),
            ("CMF", lambda o, h, l, c, v: pytafast.CMF(h, l, c, v, 14)),
            ("CLV", lambda o, h, l, c, v: pytafast.CLV(h, l, c)),
            ("CHV", lambda o, h, l, c, v: pytafast.CHV(h, l, 10)),
            ("EMV", lambda o, h, l, c, v: pytafast.EMV(h, l, v, 9)),
            ("VHF", lambda o, h, l, c, v: pytafast.VHF(c, 20)),
            ("SNR", lambda o, h, l, c, v: pytafast.SNR(h, l, c, 14)),
            ("SMI", lambda o, h, l, c, v: pytafast.SMI(h, l, c)),
            # Core TA-Lib representatives across all domains
            ("SMA", lambda o, h, l, c, v: pytafast.SMA(c, 14)),
            ("EMA", lambda o, h, l, c, v: pytafast.EMA(c, 14)),
            ("MAMA", lambda o, h, l, c, v: pytafast.MAMA(c)),
            ("BBANDS", lambda o, h, l, c, v: pytafast.BBANDS(c, 20)),
            ("SAR", lambda o, h, l, c, v: pytafast.SAR(h, l)),
            ("RSI", lambda o, h, l, c, v: pytafast.RSI(c, 14)),
            ("MACD", lambda o, h, l, c, v: pytafast.MACD(c)),
            ("ATR", lambda o, h, l, c, v: pytafast.ATR(h, l, c, 14)),
            ("ADX", lambda o, h, l, c, v: pytafast.ADX(h, l, c, 14)),
            ("STOCH", lambda o, h, l, c, v: pytafast.STOCH(h, l, c)),
            ("LINEARREG", lambda o, h, l, c, v: pytafast.LINEARREG(c, 14)),
            ("HT_TRENDLINE", lambda o, h, l, c, v: pytafast.HT_TRENDLINE(c)),
            ("CDLENGULFING", lambda o, h, l, c, v: pytafast.CDLENGULFING(o, h, l, c)),
        ]
        for name, fn in causal_calls:
            out1 = _as_tuple(fn(o, h, low, c, v))
            out2 = _as_tuple(fn(o2, h2, l2, c2, v2))
            for a, b in zip(out1, out2):
                p1 = a[: cutoff + 1]
                p2 = b[: cutoff + 1]
                np.testing.assert_array_equal(
                    np.isnan(p1),
                    np.isnan(p2),
                    err_msg=f"{name} NaN prefix changed after future perturbation",
                )
                m = ~np.isnan(p1)
                np.testing.assert_array_equal(
                    p1[m],
                    p2[m],
                    err_msg=f"{name} leaked future data into indices <= {cutoff}",
                )

    def test_closed_form_linear_ramp(self):
        a = 2.5
        b = 100.0
        n_pts = 100
        t = np.arange(n_pts, dtype=np.float64)
        x = a * t + b
        p = 10

        # Exact linear regression and moving average lag formulas on x_t = a*t + b.
        slope = pytafast.LINEARREG_SLOPE(x, p)
        lr = pytafast.LINEARREG(x, p)
        tsf = pytafast.TSF(x, p)
        sma = pytafast.SMA(x, p)
        wma = pytafast.WMA(x, p)

        np.testing.assert_allclose(slope[p - 1 :], a, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(lr[p - 1 :], x[p - 1 :], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(tsf[p - 1 :], x[p - 1 :] + a, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            sma[p - 1 :], x[p - 1 :] - a * (p - 1) / 2.0, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            wma[p - 1 :], x[p - 1 :] - a * (p - 1) / 3.0, rtol=1e-10, atol=1e-10
        )

        # HMA(n=4) has exact zero lag on a linear ramp.
        hma4 = pytafast.HMA(x, 4)
        m = ~np.isnan(hma4)
        np.testing.assert_allclose(hma4[m], x[m], rtol=1e-10, atol=1e-10)

        # Monotonic ramp: RSI == 100 (up) / 0 (down), CMO == +100 / -100, AROON == (0, 100).
        rsi_up = pytafast.RSI(x, 14)
        rsi_dn = pytafast.RSI(500.0 - a * t, 14)
        np.testing.assert_allclose(rsi_up[~np.isnan(rsi_up)], 100.0, atol=1e-10)
        np.testing.assert_allclose(rsi_dn[~np.isnan(rsi_dn)], 0.0, atol=1e-10)

        cmo_up = pytafast.CMO(x, 14)
        cmo_dn = pytafast.CMO(500.0 - a * t, 14)
        np.testing.assert_allclose(cmo_up[~np.isnan(cmo_up)], 100.0, atol=1e-10)
        np.testing.assert_allclose(cmo_dn[~np.isnan(cmo_dn)], -100.0, atol=1e-10)

        adn, aup = pytafast.AROON(x + 1.0, x - 1.0, 14)
        np.testing.assert_allclose(aup[~np.isnan(aup)], 100.0, atol=1e-10)
        np.testing.assert_allclose(adn[~np.isnan(adn)], 0.0, atol=1e-10)

        # VHF on linear ramp: (hmax - lmin) / sum(|diff|) == (p - 1) / p.
        vhf = pytafast.VHF(x, p)
        np.testing.assert_allclose(
            vhf[~np.isnan(vhf)], (p - 1) / p, rtol=1e-10, atol=1e-10
        )

        # DPO on linear ramp: x[t] - SMA[t + shift] == a * ((p - 1)/2 - shift).
        dpo = pytafast.DPO(x, p)
        shift = p // 2 + 1
        expected_dpo = a * ((p - 1) / 2.0 - shift)
        np.testing.assert_allclose(
            dpo[~np.isnan(dpo)], expected_dpo, rtol=1e-10, atol=1e-10
        )


# ===========================================================================
# 5. Wrapper & Representation Invariants
# ===========================================================================


class TestWrapperInvariants:
    def test_numpy_vs_pandas_equivalence(self):
        o, h, low, c, v = _make_ohlcv(77, n=160)
        idx = pd.date_range("2025-01-01", periods=len(c), freq="D")
        o_s = pd.Series(o, index=idx)
        h_s = pd.Series(h, index=idx)
        l_s = pd.Series(low, index=idx)
        c_s = pd.Series(c, index=idx)
        v_s = pd.Series(v, index=idx)

        cases = [
            ("ZIGZAG", lambda o, h, l, c, v: pytafast.ZIGZAG(h, l, 5.0, True)),
            ("ALMA", lambda o, h, l, c, v: pytafast.ALMA(c, 9)),
            ("EVWMA", lambda o, h, l, c, v: pytafast.EVWMA(c, v, 14)),
            ("ZLEMA", lambda o, h, l, c, v: pytafast.ZLEMA(c, 14)),
            ("HMA", lambda o, h, l, c, v: pytafast.HMA(c, 16)),
            (
                "DonchianChannel",
                lambda o, h, l, c, v: pytafast.DonchianChannel(h, l, 10),
            ),
            ("GMMA", lambda o, h, l, c, v: pytafast.GMMA(c)),
            ("KST", lambda o, h, l, c, v: pytafast.KST(c)),
            (
                "keltnerChannels",
                lambda o, h, l, c, v: pytafast.keltnerChannels(h, l, c, 14),
            ),
            ("CMF", lambda o, h, l, c, v: pytafast.CMF(h, l, c, v, 14)),
            ("CLV", lambda o, h, l, c, v: pytafast.CLV(h, l, c)),
            ("CHV", lambda o, h, l, c, v: pytafast.CHV(h, l, 10)),
            ("DPO", lambda o, h, l, c, v: pytafast.DPO(c, 10)),
            ("EMV", lambda o, h, l, c, v: pytafast.EMV(h, l, v, 9)),
            ("VHF", lambda o, h, l, c, v: pytafast.VHF(c, 20)),
            ("SNR", lambda o, h, l, c, v: pytafast.SNR(h, l, c, 14)),
            ("SMI", lambda o, h, l, c, v: pytafast.SMI(h, l, c)),
            ("MAMA", lambda o, h, l, c, v: pytafast.MAMA(c)),
            ("BBANDS", lambda o, h, l, c, v: pytafast.BBANDS(c, 20)),
            ("MACD", lambda o, h, l, c, v: pytafast.MACD(c)),
            ("HT_SINE", lambda o, h, l, c, v: pytafast.HT_SINE(c)),
        ]
        for name, fn in cases:
            np_out = _as_tuple(fn(o, h, low, c, v))
            pd_out = _as_tuple(fn(o_s, h_s, l_s, c_s, v_s))
            assert len(np_out) == len(pd_out), f"{name} tuple arity mismatch"
            for a_np, a_pd in zip(np_out, pd_out):
                assert isinstance(a_pd, pd.Series), f"{name} did not return Series"
                assert a_pd.index.equals(idx), f"{name} did not preserve index"
                _assert_allclose_valid(a_np, a_pd.to_numpy(), rtol=1e-12, atol=1e-12)

    def test_sync_vs_aio_equivalence(self):
        o, h, low, c, v = _make_ohlcv(88, n=140)

        calls = [
            ("SMA", (c, 14)),
            ("MAMA", (c,)),
            ("MACD", (c,)),
            ("ATR", (h, low, c, 14)),
            ("ALMA", (c, 9)),
            ("EVWMA", (c, v, 14)),
            ("ZLEMA", (c, 14)),
            ("ZIGZAG", (h, low, 5.0, True)),
            ("HMA", (c, 16)),
            ("SMI", (h, low, c)),
            ("KST", (c,)),
            ("CDLENGULFING", (o, h, low, c)),
        ]

        async def _run():
            for name, args in calls:
                sync_res = _as_tuple(getattr(pytafast, name)(*args))
                async_res = _as_tuple(await getattr(pytafast.aio, name)(*args))
                for s, a in zip(sync_res, async_res):
                    _assert_allclose_valid(s, a, rtol=0.0, atol=0.0)

        asyncio.run(_run())

    def test_non_contiguous_slice_equivalence(self):
        o, h, low, c, v = _make_ohlcv(55, n=240)
        os_, hs, ls, cs, vs = o[::2], h[::2], low[::2], c[::2], v[::2]
        assert not cs.flags["C_CONTIGUOUS"]
        oc, hc, lc, cc, vc = (np.ascontiguousarray(a) for a in (os_, hs, ls, cs, vs))

        for name, fn in [
            ("SMA", lambda o, h, l, c, v: pytafast.SMA(c, 10)),
            ("ALMA", lambda o, h, l, c, v: pytafast.ALMA(c, 9)),
            ("EVWMA", lambda o, h, l, c, v: pytafast.EVWMA(c, v, 14)),
            ("ZLEMA", lambda o, h, l, c, v: pytafast.ZLEMA(c, 14)),
            ("ZIGZAG", lambda o, h, l, c, v: pytafast.ZIGZAG(h, l, 5.0, True)),
            ("HMA", lambda o, h, l, c, v: pytafast.HMA(c, 16)),
            ("ATR", lambda o, h, l, c, v: pytafast.ATR(h, l, c, 14)),
            ("CMF", lambda o, h, l, c, v: pytafast.CMF(h, l, c, v, 14)),
            ("SMI", lambda o, h, l, c, v: pytafast.SMI(h, l, c)),
        ]:
            s_out = _as_tuple(fn(os_, hs, ls, cs, vs))
            c_out = _as_tuple(fn(oc, hc, lc, cc, vc))
            for a, b in zip(s_out, c_out):
                _assert_allclose_valid(a, b, rtol=0.0, atol=0.0)

    def test_input_immutability(self):
        o, h, low, c, v = _make_ohlcv(66, n=120)
        snapshots = [arr.copy() for arr in (o, h, low, c, v)]
        for arr in (o, h, low, c, v):
            arr.flags.writeable = False

        pytafast.SMA(c, 14)
        pytafast.MAMA(c)
        pytafast.ALMA(c, 9)
        pytafast.EVWMA(c, v, 14)
        pytafast.ZLEMA(c, 14)
        pytafast.ZIGZAG(h, low, 5.0, True)
        pytafast.HMA(c, 16)
        pytafast.SMI(h, low, c)
        pytafast.KST(c)
        pytafast.CMF(h, low, c, v, 14)
        pytafast.CDLENGULFING(o, h, low, c)

        for arr, snap in zip((o, h, low, c, v), snapshots):
            np.testing.assert_array_equal(arr, snap)
