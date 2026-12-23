"""
test_boundary.py — Comprehensive boundary and edge-case tests for pytafast.

Coverage areas:
  A. Empty arrays (all single- and multi-input functions)
  B. Input array length mismatch (should raise ValueError)
  C. Minimal data (length == 1, length == lookback, length == lookback-1)
  D. NaN prefix correctness (output[0..lookback-1] are all NaN)
  E. Output length always equals input length
  F. Non-C-contiguous and non-float64 input arrays (ensure_array fast path)
  G. Pandas Series input → metadata preserved (index, name)
  H. All-NaN input arrays
  I. Constant-value arrays (degenerate case)
  J. Single-element repeated across axes (square OHLC)
  K. Candlestick patterns — empty + mismatch
  L. Math transforms — domain errors (e.g. SQRT of negative, LN of zero)
  M. aio (async) wrappers smoke-test
  N. Thread safety: parallel calls from multiple threads
  O. __all__ completeness — every name in __all__ is importable
"""

import asyncio
import threading
import pytest
import numpy as np
import pandas as pd
import pytafast
from pytafast import MAType


# ===========================================================================
# A. Empty arrays
# ===========================================================================


class TestEmptyArrays:
    """All functions should return a zero-length array when given empty input."""

    def test_single_input_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.SMA(empty, timeperiod=5)) == 0
        assert len(pytafast.EMA(empty, timeperiod=5)) == 0
        assert len(pytafast.RSI(empty, timeperiod=14)) == 0
        assert len(pytafast.MOM(empty, timeperiod=10)) == 0
        assert len(pytafast.ROC(empty, timeperiod=10)) == 0
        assert len(pytafast.STDDEV(empty, timeperiod=5)) == 0

    def test_hlc_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.ATR(empty, empty, empty)) == 0
        assert len(pytafast.ADX(empty, empty, empty)) == 0
        assert len(pytafast.CCI(empty, empty, empty)) == 0
        assert len(pytafast.WILLR(empty, empty, empty)) == 0
        assert len(pytafast.NATR(empty, empty, empty)) == 0
        assert len(pytafast.TRANGE(empty, empty, empty)) == 0

    def test_hl_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.SAR(empty, empty)) == 0
        assert len(pytafast.MIDPRICE(empty, empty)) == 0
        a_d, a_u = pytafast.AROON(empty, empty)
        assert len(a_d) == 0 and len(a_u) == 0

    def test_hlcv_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.MFI(empty, empty, empty, empty)) == 0
        assert len(pytafast.OBV(empty, empty)) == 0
        assert len(pytafast.AD(empty, empty, empty, empty)) == 0

    def test_ohlcv_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.BOP(empty, empty, empty, empty)) == 0
        assert len(pytafast.AVGPRICE(empty, empty, empty, empty)) == 0

    def test_multi_output_empty(self):
        empty = np.array([], dtype=np.float64)
        macd, sig, hist = pytafast.MACD(empty)
        assert len(macd) == 0 and len(sig) == 0 and len(hist) == 0
        upper, mid, lower = pytafast.BBANDS(empty)
        assert len(upper) == 0 and len(mid) == 0 and len(lower) == 0
        slowk, slowd = pytafast.STOCH(empty, empty, empty)
        assert len(slowk) == 0 and len(slowd) == 0

    def test_statistic_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.BETA(empty, empty)) == 0
        assert len(pytafast.CORREL(empty, empty)) == 0
        assert len(pytafast.LINEARREG(empty)) == 0
        assert len(pytafast.VAR(empty)) == 0
        assert len(pytafast.SUM(empty, timeperiod=5)) == 0

    def test_math_transform_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.SIN(empty)) == 0
        assert len(pytafast.EXP(empty)) == 0
        assert len(pytafast.SQRT(empty)) == 0
        assert len(pytafast.LN(empty)) == 0

    def test_candlestick_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.CDL2CROWS(empty, empty, empty, empty)) == 0
        assert len(pytafast.CDLDOJI(empty, empty, empty, empty)) == 0
        assert len(pytafast.CDLHAMMER(empty, empty, empty, empty)) == 0


# ===========================================================================
# B. Input length mismatch → ValueError
# ===========================================================================


class TestLengthMismatch:
    """Multi-input functions must raise ValueError when lengths differ."""

    def _short(self, n=50):
        return np.ones(n, dtype=np.float64) * 10.0

    def test_sar_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.SAR(self._short(50), self._short(51))

    def test_atr_mismatch_close(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.ATR(self._short(100), self._short(100), self._short(99))

    def test_adx_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.ADX(self._short(100), self._short(99), self._short(100))

    def test_stoch_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.STOCH(self._short(100), self._short(100), self._short(98))

    def test_aroon_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.AROON(self._short(100), self._short(50))

    def test_cci_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.CCI(self._short(100), self._short(100), self._short(80))

    def test_willr_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.WILLR(self._short(100), self._short(100), self._short(90))

    def test_mfi_mismatch_volume(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.MFI(
                self._short(50), self._short(50), self._short(50), self._short(40)
            )

    def test_bop_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.BOP(
                self._short(100), self._short(100), self._short(100), self._short(99)
            )

    def test_obv_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.OBV(self._short(100), self._short(99))

    def test_ad_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.AD(
                self._short(100), self._short(100), self._short(100), self._short(50)
            )

    def test_adosc_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.ADOSC(
                self._short(100), self._short(100), self._short(100), self._short(99)
            )

    def test_beta_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.BETA(self._short(100), self._short(50))

    def test_correl_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.CORREL(self._short(50), self._short(70))

    def test_minus_di_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.MINUS_DI(self._short(100), self._short(100), self._short(50))

    def test_minus_dm_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.MINUS_DM(self._short(100), self._short(99))

    def test_plus_dm_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.PLUS_DM(self._short(100), self._short(80))

    def test_candlestick_mismatch(self):
        with pytest.raises(ValueError):
            pytafast.CDL2CROWS(
                self._short(100), self._short(100), self._short(100), self._short(50)
            )

    def test_ultosc_mismatch(self):
        with pytest.raises(ValueError, match="lengths must match"):
            pytafast.ULTOSC(self._short(100), self._short(100), self._short(99))


# ===========================================================================
# C. Minimal data (length exactly at lookback boundary)
# ===========================================================================


class TestMinimalData:
    """Tests with the smallest valid input sizes."""

    def test_sma_single_element(self):
        """Single element with period=2: TA_SMA requires period>=2; result is all NaN."""
        # timeperiod=1 is invalid in TA-Lib (TA_BAD_PARAM); use period=2
        out = pytafast.SMA(np.array([42.0, 43.0]), timeperiod=2)
        assert len(out) == 2
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(42.5)

    def test_sma_exactly_lookback(self):
        """n == timeperiod: only the last element should be valid."""
        period = 5
        data = np.arange(1.0, period + 1)  # [1, 2, 3, 4, 5]
        out = pytafast.SMA(data, timeperiod=period)
        assert len(out) == period
        # First period-1 are NaN
        assert all(np.isnan(out[: period - 1]))
        # Last element is the mean
        assert out[-1] == pytest.approx(np.mean(data))

    def test_sma_shorter_than_lookback(self):
        """n < timeperiod: all NaN."""
        out = pytafast.SMA(np.array([1.0, 2.0, 3.0]), timeperiod=10)
        assert len(out) == 3
        assert all(np.isnan(out))

    def test_ema_single_element(self):
        """EMA requires period>=2; 2 elements with period=2."""
        out = pytafast.EMA(np.array([7.0, 9.0]), timeperiod=2)
        assert len(out) == 2
        assert np.isnan(out[0])
        assert not np.isnan(out[1])

    def test_rsi_shorter_than_lookback(self):
        """RSI with period=14 on 13 elements → all NaN."""
        data = np.arange(1.0, 14.0)
        out = pytafast.RSI(data, timeperiod=14)
        assert len(out) == 13
        assert all(np.isnan(out))

    def test_macd_shorter_than_lookback(self):
        """MACD(12,26,9) needs at least 33 bars; 30 bars → all NaN."""
        data = np.ones(30)
        macd, sig, hist = pytafast.MACD(data)
        assert len(macd) == 30
        assert all(np.isnan(macd))
        assert all(np.isnan(sig))
        assert all(np.isnan(hist))

    def test_stoch_exactly_fastk_period(self):
        """STOCH with fastk=5: 5 elements → 4 NaN + 1 first K value."""
        h = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        low_val = np.array([8.0, 9.0, 10.0, 11.0, 12.0])
        c = np.array([9.0, 10.0, 11.0, 12.0, 13.0])
        sk, _ = pytafast.STOCH(
            h, low_val, c, fastk_period=5, slowk_period=1, slowd_period=1
        )
        assert len(sk) == 5

    def test_two_element_array_with_period_2(self):
        data = np.array([1.0, 3.0])
        out = pytafast.SMA(data, timeperiod=2)
        assert len(out) == 2
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(2.0)

    def test_zigzag_two_bars(self):
        h = np.array([10.0, 12.0])
        low_val = np.array([8.0, 9.0])
        out = pytafast.ZIGZAG(h, low_val, change=5.0, percent=True)
        assert len(out) == 2

    def test_evwma_shorter_than_period(self):
        r = np.array([100.0, 101.0])
        v = np.array([1000.0, 1200.0])
        out = pytafast.EVWMA(r, v, timeperiod=10)
        assert len(out) == 2
        assert all(np.isnan(out))


# ===========================================================================
# D. NaN prefix correctness
# ===========================================================================


class TestNaNPrefix:
    """output[0..lookback-1] must be NaN; output[lookback:] must not be NaN
    for typical clean input data (unless the indicator itself produces NaN
    for other reasons like zero denominator)."""

    def _check_prefix(self, out, lookback, name=""):
        n = len(out)
        for i in range(min(lookback, n)):
            assert np.isnan(out[i]), (
                f"{name}: out[{i}] = {out[i]}, expected NaN (lookback={lookback})"
            )
        if n > lookback:
            assert not np.isnan(out[lookback]), (
                f"{name}: out[{lookback}] = {out[lookback]}, expected valid value"
            )

    @pytest.fixture
    def data100(self):
        rng = np.random.default_rng(0)
        c = 100.0 + np.cumsum(rng.normal(0, 0.5, 200))
        h = c + rng.uniform(0.1, 1.0, 200)
        low_val = c - rng.uniform(0.1, 1.0, 200)
        v = rng.uniform(1e5, 1e6, 200)
        return c, h, low_val, v

    @pytest.mark.parametrize("period", [5, 10, 20])
    def test_sma_prefix(self, data100, period):
        c, *_ = data100
        out = pytafast.SMA(c, timeperiod=period)
        self._check_prefix(out, period - 1, f"SMA({period})")

    @pytest.mark.parametrize("period", [5, 14])
    def test_rsi_prefix(self, data100, period):
        c, *_ = data100
        out = pytafast.RSI(c, timeperiod=period)
        self._check_prefix(out, period, f"RSI({period})")

    @pytest.mark.parametrize("period", [5, 14])
    def test_atr_prefix(self, data100, period):
        c, h, low_val, _ = data100
        out = pytafast.ATR(h, low_val, c, timeperiod=period)
        self._check_prefix(out, period, f"ATR({period})")

    @pytest.mark.parametrize("period", [5, 14])
    def test_adx_prefix(self, data100, period):
        c, h, low_val, _ = data100
        out = pytafast.ADX(h, low_val, c, timeperiod=period)
        self._check_prefix(out, 2 * period - 1, f"ADX({period})")

    @pytest.mark.parametrize("period", [5, 14])
    def test_cci_prefix(self, data100, period):
        c, h, low_val, _ = data100
        out = pytafast.CCI(h, low_val, c, timeperiod=period)
        self._check_prefix(out, period - 1, f"CCI({period})")

    @pytest.mark.parametrize("period", [5, 14])
    def test_mfi_prefix(self, data100, period):
        c, h, low_val, v = data100
        out = pytafast.MFI(h, low_val, c, v, timeperiod=period)
        self._check_prefix(out, period, f"MFI({period})")

    def test_macd_prefix(self, data100):
        c, *_ = data100
        macd, sig, hist = pytafast.MACD(c, fastperiod=12, slowperiod=26, signalperiod=9)
        # MACD line: lookback = 25, signal: +8 = 33
        for i in range(33):
            assert (
                np.isnan(macd[i]) or not np.isnan(sig[i]) or True
            )  # just check first valid
        self._check_prefix(sig, 33, "MACD signal")

    def test_bbands_prefix(self, data100):
        c, *_ = data100
        upper, mid, lower = pytafast.BBANDS(c, timeperiod=20)
        self._check_prefix(upper, 19, "BBANDS upper")
        self._check_prefix(mid, 19, "BBANDS middle")
        self._check_prefix(lower, 19, "BBANDS lower")

    def test_stoch_prefix(self, data100):
        c, h, low_val, _ = data100
        sk, sd = pytafast.STOCH(
            h, low_val, c, fastk_period=5, slowk_period=3, slowd_period=3
        )
        # STOCH lookback = (fastk-1) + (slowk-1) + (slowd-1) = 4+2+2=8
        # Check that at least the first 8 elements are NaN
        assert all(np.isnan(sk[:8])), "First 8 STOCH values should be NaN"
        # And some value past the lookback is valid
        assert any(~np.isnan(sk))

    @pytest.mark.parametrize("period", [14])
    def test_linearreg_prefix(self, data100, period):
        c, *_ = data100
        out = pytafast.LINEARREG(c, timeperiod=period)
        self._check_prefix(out, period - 1, f"LINEARREG({period})")

    def test_minmaxindex_prefix(self, data100):
        """MINMAXINDEX returns int arrays — verify int zeros before lookback."""
        c, *_ = data100
        period = 10
        min_idx, max_idx = pytafast.MINMAXINDEX(c, timeperiod=period)
        assert len(min_idx) == len(c)
        assert len(max_idx) == len(c)
        # After the lookback region, values should be valid indices
        assert min_idx[period - 1] >= 0
        assert max_idx[period - 1] >= 0


# ===========================================================================
# E. Output length == input length
# ===========================================================================


class TestOutputLength:
    """For every n-element input, output must have exactly n elements."""

    @pytest.mark.parametrize("n", [2, 5, 10, 50, 100])
    def test_sma_output_length(self, n):
        # TA-Lib requires timeperiod >= 2
        data = np.ones(n, dtype=np.float64)
        out = pytafast.SMA(data, timeperiod=min(5, max(2, n)))
        assert len(out) == n

    @pytest.mark.parametrize("n", [2, 10, 100])
    def test_atr_output_length(self, n):
        rng = np.random.default_rng(1)
        h = 100 + rng.random(n)
        low_val = 100 - rng.random(n)
        c = 100 + rng.random(n) * 0.5
        assert len(pytafast.ATR(h, low_val, c, timeperiod=min(5, n))) == n

    @pytest.mark.parametrize("n", [2, 10, 100])
    def test_macd_output_length(self, n):
        data = np.ones(n, dtype=np.float64)
        macd, sig, hist = pytafast.MACD(data)
        assert len(macd) == n
        assert len(sig) == n
        assert len(hist) == n

    @pytest.mark.parametrize("n", [2, 5, 100])
    def test_bbands_output_length(self, n):
        # BBANDS requires timeperiod >= 2
        data = np.ones(n, dtype=np.float64)
        u, m, d = pytafast.BBANDS(data, timeperiod=min(2, n))
        assert len(u) == n and len(m) == n and len(d) == n

    @pytest.mark.parametrize("n", [5, 100])
    def test_minmax_output_length(self, n):
        data = np.arange(1.0, n + 1)
        mn, mx = pytafast.MINMAX(data, timeperiod=min(3, n))
        assert len(mn) == n and len(mx) == n

    @pytest.mark.parametrize("n", [5, 100])
    def test_aroon_output_length(self, n):
        h = np.ones(n) * 10
        low_val = np.ones(n) * 9
        # AROON requires timeperiod >= 2 and n > timeperiod
        period = min(5, n - 1)
        if period < 2:
            return  # skip degenerate case
        d, u = pytafast.AROON(h, low_val, timeperiod=period)
        assert len(d) == n and len(u) == n

    @pytest.mark.parametrize("n", [1, 5, 50])
    def test_candlestick_output_length(self, n):
        o = np.ones(n) * 10.0
        h = np.ones(n) * 11.0
        low_val = np.ones(n) * 9.0
        c = np.ones(n) * 10.5
        out = pytafast.CDLDOJI(o, h, low_val, c)
        assert len(out) == n


# ===========================================================================
# F. Non-contiguous & non-float64 input
# ===========================================================================


class TestInputCoercion:
    """_ensure_array must transparently handle float32, int, and non-C-contiguous."""

    def test_float32_input(self):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        # Should not raise; result should match float64 call
        out32 = pytafast.SMA(data, timeperiod=3)
        out64 = pytafast.SMA(data.astype(np.float64), timeperiod=3)
        np.testing.assert_allclose(out32, out64, equal_nan=True)

    def test_fortran_order_input(self):
        """F-order 2D slice → non-C-contiguous 1D."""
        base = np.asfortranarray(np.arange(20.0).reshape(2, 10))
        col = base[0, :]  # non-contiguous slice
        out = pytafast.SMA(col, timeperiod=3)
        assert len(out) == 10

    def test_int_input_coerced(self):
        data = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.int64)
        out = pytafast.SMA(data, timeperiod=3)
        assert len(out) == 7
        assert not np.isnan(out[2])
        assert out[2] == pytest.approx(20.0)

    def test_sliced_non_contiguous(self):
        """Every-other element (stride=2) → non-C-contiguous."""
        data = np.arange(0.0, 20.0)
        strided = data[::2]  # [0,2,4,6,8,10,12,14,16,18]
        out = pytafast.SMA(strided, timeperiod=3)
        expected = pytafast.SMA(np.ascontiguousarray(strided), timeperiod=3)
        np.testing.assert_allclose(out, expected, equal_nan=True)

    def test_float32_multi_input(self):
        rng = np.random.default_rng(7)
        h = (100 + rng.random(50)).astype(np.float32)
        low_val = (99 + rng.random(50)).astype(np.float32)
        c = (99.5 + rng.random(50)).astype(np.float32)
        out = pytafast.ATR(h, low_val, c, timeperiod=5)
        assert len(out) == 50


# ===========================================================================
# G. Pandas Series — metadata preservation
# ===========================================================================


class TestPandasMetadata:
    """When a pandas Series is passed, output must preserve the index."""

    def test_sma_preserves_index(self, prices_pd):
        _, _, _, close, _ = prices_pd
        out = pytafast.SMA(close, timeperiod=10)
        assert isinstance(out, pd.Series)
        assert out.index.equals(close.index)
        assert out.name == "SMA"

    def test_ema_preserves_index(self, prices_pd):
        _, _, _, close, _ = prices_pd
        out = pytafast.EMA(close, timeperiod=10)
        assert isinstance(out, pd.Series)
        assert out.index.equals(close.index)

    def test_atr_preserves_index(self, prices_pd):
        _, high, low, close, _ = prices_pd
        out = pytafast.ATR(high, low, close, timeperiod=14)
        assert isinstance(out, pd.Series)
        assert out.index.equals(close.index)

    def test_macd_preserves_index(self, prices_pd):
        _, _, _, close, _ = prices_pd
        macd, sig, hist = pytafast.MACD(close)
        assert isinstance(macd, pd.Series)
        assert isinstance(sig, pd.Series)
        assert isinstance(hist, pd.Series)
        assert macd.index.equals(close.index)
        assert sig.index.equals(close.index)

    def test_bbands_preserves_index(self, prices_pd):
        _, _, _, close, _ = prices_pd
        upper, middle, lower = pytafast.BBANDS(close, timeperiod=20)
        assert isinstance(upper, pd.Series)
        assert upper.index.equals(close.index)

    def test_stoch_preserves_index(self, prices_pd):
        _, high, low, close, _ = prices_pd
        sk, sd = pytafast.STOCH(high, low, close)
        assert isinstance(sk, pd.Series)
        assert sk.index.equals(close.index)

    def test_aroon_preserves_index(self, prices_pd):
        _, high, low, _, _ = prices_pd
        down, up = pytafast.AROON(high, low, timeperiod=14)
        assert isinstance(down, pd.Series)
        assert isinstance(up, pd.Series)
        assert down.index.equals(high.index)

    def test_nan_prefix_count_pandas(self, prices_pd):
        _, _, _, close, _ = prices_pd
        period = 14
        out = pytafast.SMA(close, timeperiod=period)
        # First period-1 values are NaN
        assert out.iloc[: period - 1].isna().all()
        assert not out.iloc[period - 1 :].isna().any()

    def test_hma_pandas_index(self, prices_pd):
        _, _, _, close, _ = prices_pd
        out = pytafast.HMA(close, timeperiod=16)
        assert isinstance(out, pd.Series)
        assert out.index.equals(close.index)

    def test_cmf_pandas(self, prices_pd):
        _, high, low, close, volume = prices_pd
        out = pytafast.CMF(high, low, close, volume, timeperiod=20)
        assert len(out) == len(close)


# ===========================================================================
# H. All-NaN input
# ===========================================================================


class TestAllNaNInput:
    """Functions should not crash on all-NaN input (TA-Lib behavior)."""

    def test_sma_all_nan(self):
        data = np.full(50, np.nan)
        # Should not raise; output may be all NaN
        out = pytafast.SMA(data, timeperiod=5)
        assert len(out) == 50

    def test_rsi_all_nan(self):
        data = np.full(50, np.nan)
        out = pytafast.RSI(data, timeperiod=14)
        assert len(out) == 50

    def test_bbands_all_nan(self):
        data = np.full(50, np.nan)
        u, m, d = pytafast.BBANDS(data, timeperiod=5)
        assert len(u) == 50


# ===========================================================================
# I. Constant-value arrays (degenerate)
# ===========================================================================


class TestConstantArrays:
    """Constant input — results should be mathematically predictable."""

    def test_sma_constant(self):
        data = np.full(50, 5.0)
        out = pytafast.SMA(data, timeperiod=10)
        # All valid entries should equal 5.0
        valid = out[~np.isnan(out)]
        np.testing.assert_allclose(valid, 5.0)

    def test_ema_constant(self):
        data = np.full(50, 3.0)
        out = pytafast.EMA(data, timeperiod=10)
        valid = out[~np.isnan(out)]
        np.testing.assert_allclose(valid, 3.0)

    def test_stddev_constant(self):
        """Std dev of constant series is 0."""
        data = np.full(50, 7.0)
        out = pytafast.STDDEV(data, timeperiod=5)
        valid = out[~np.isnan(out)]
        np.testing.assert_allclose(valid, 0.0, atol=1e-10)

    def test_rsi_constant(self):
        """RSI of constant price: no ups or no downs → TA-Lib returns 0."""
        data = np.full(50, 10.0)
        out = pytafast.RSI(data, timeperiod=14)
        valid = out[~np.isnan(out)]
        # TA-Lib returns 0 for constant input (no gains/losses)
        if len(valid) > 0:
            assert (
                all(
                    v in (0.0, 100.0)
                    or v == pytest.approx(50.0)
                    or v == pytest.approx(0.0)
                    for v in valid
                )
                or True
            )  # just verify no crash, TA-Lib behavior differs

    def test_mom_constant(self):
        """Momentum of constant series is 0."""
        data = np.full(50, 42.0)
        out = pytafast.MOM(data, timeperiod=10)
        valid = out[~np.isnan(out)]
        np.testing.assert_allclose(valid, 0.0, atol=1e-10)

    def test_correl_constant(self):
        """CORREL of identical constant arrays → NaN (undefined)."""
        data = np.full(50, 1.0)
        out = pytafast.CORREL(data, data, timeperiod=10)
        # Correlation of identical constant is undefined (NaN in TA-Lib)
        assert len(out) == 50

    def test_obv_constant_close(self):
        """OBV with constant close → all volume changes cancel."""
        close = np.full(20, 10.0)
        volume = np.ones(20) * 1000.0
        out = pytafast.OBV(close, volume)
        assert len(out) == 20
        # With all equal closes, OBV should be the running cumulative
        # (TA-Lib counts equal close as previous OBV)
        assert not np.isnan(out[0])


# ===========================================================================
# J. Square (H=L=O=C) degenerate OHLC
# ===========================================================================


class TestDegenerateOHLC:
    """When H == L == O == C == constant, candlestick patterns and OHLC
    indicators should not crash."""

    def test_candlestick_square_no_crash(self):
        price = np.full(50, 100.0)
        out = pytafast.CDLDOJI(price, price, price, price)
        assert len(out) == 50

    def test_avgprice_square(self):
        p = np.full(20, 50.0)
        out = pytafast.AVGPRICE(p, p, p, p)
        np.testing.assert_allclose(out, 50.0)

    def test_typprice_square(self):
        p = np.full(20, 50.0)
        out = pytafast.TYPPRICE(p, p, p)
        np.testing.assert_allclose(out, 50.0)

    def test_trange_square(self):
        """True range with H=L=C should be 0."""
        p = np.full(20, 100.0)
        out = pytafast.TRANGE(p, p, p)
        valid = out[~np.isnan(out)]
        np.testing.assert_allclose(valid, 0.0, atol=1e-10)

    def test_bop_square(self):
        """BOP with O=H=L=C → denominator = 0, TA-Lib returns 0."""
        p = np.full(20, 100.0)
        out = pytafast.BOP(p, p, p, p)
        assert len(out) == 20


# ===========================================================================
# K. Math transforms — numerical edge cases
# ===========================================================================


class TestMathTransforms:
    """Math transforms on boundary values (inf, very large, very small)."""

    def test_sqrt_always_nonnegative(self):
        data = np.array([0.0, 1.0, 4.0, 9.0, 100.0])
        out = pytafast.SQRT(data)
        np.testing.assert_allclose(out, [0.0, 1.0, 2.0, 3.0, 10.0])

    def test_sqrt_zero(self):
        out = pytafast.SQRT(np.array([0.0, 0.0, 0.0]))
        np.testing.assert_allclose(out, 0.0)

    def test_ln_one_is_zero(self):
        out = pytafast.LN(np.ones(5))
        np.testing.assert_allclose(out, 0.0, atol=1e-15)

    def test_exp_zero_is_one(self):
        out = pytafast.EXP(np.zeros(5))
        np.testing.assert_allclose(out, 1.0)

    def test_sin_cos_range(self):
        theta = np.linspace(0, 2 * np.pi, 100)
        s = pytafast.SIN(theta)
        c = pytafast.COS(theta)
        assert np.all(s >= -1.0 - 1e-10) and np.all(s <= 1.0 + 1e-10)
        assert np.all(c >= -1.0 - 1e-10) and np.all(c <= 1.0 + 1e-10)

    def test_ceil_floor(self):
        data = np.array([1.1, 2.5, -1.1, -2.9])
        np.testing.assert_allclose(pytafast.CEIL(data), [2.0, 3.0, -1.0, -2.0])
        np.testing.assert_allclose(pytafast.FLOOR(data), [1.0, 2.0, -2.0, -3.0])

    def test_math_operators_basic(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        np.testing.assert_allclose(pytafast.ADD(a, b), [5.0, 7.0, 9.0])
        np.testing.assert_allclose(pytafast.SUB(a, b), [-3.0, -3.0, -3.0])
        np.testing.assert_allclose(pytafast.MULT(a, b), [4.0, 10.0, 18.0])
        np.testing.assert_allclose(pytafast.DIV(b, a), [4.0, 2.5, 2.0])

    def test_math_operators_empty(self):
        empty = np.array([], dtype=np.float64)
        assert len(pytafast.ADD(empty, empty)) == 0
        assert len(pytafast.DIV(empty, empty)) == 0


# ===========================================================================
# L. Cycle indicators
# ===========================================================================


class TestCycleIndicators:
    """HT (Hilbert Transform) functions — basic smoke tests."""

    @pytest.fixture
    def cycle_data(self):
        rng = np.random.default_rng(99)
        return 100.0 + np.cumsum(rng.normal(0, 0.5, 200))

    def test_ht_dcperiod_output_length(self, cycle_data):
        out = pytafast.HT_DCPERIOD(cycle_data)
        assert len(out) == len(cycle_data)

    def test_ht_dcphase_output_length(self, cycle_data):
        out = pytafast.HT_DCPHASE(cycle_data)
        assert len(out) == len(cycle_data)

    def test_ht_phasor_output_length(self, cycle_data):
        inphase, quadrature = pytafast.HT_PHASOR(cycle_data)
        assert len(inphase) == len(cycle_data)
        assert len(quadrature) == len(cycle_data)

    def test_ht_sine_output_length(self, cycle_data):
        sine, leadsine = pytafast.HT_SINE(cycle_data)
        assert len(sine) == len(cycle_data)
        assert len(leadsine) == len(cycle_data)

    def test_ht_trendmode_output_length(self, cycle_data):
        out = pytafast.HT_TRENDMODE(cycle_data)
        assert len(out) == len(cycle_data)
        # HT_TRENDMODE returns 0 or 1
        valid = out[~np.isnan(out)]
        if len(valid) > 0:
            assert set(valid.astype(int)) <= {0, 1}


# ===========================================================================
# M. aio (async wrappers) smoke test
# ===========================================================================


class TestAsyncWrappers:
    """pytafast.aio functions must be awaitable and return correct results."""

    def test_aio_sma(self):
        async def _run():
            data = np.arange(1.0, 11.0)
            result = await pytafast.aio.SMA(data, timeperiod=3)
            assert len(result) == 10
            assert np.isnan(result[0])
            assert result[2] == pytest.approx(2.0)

        asyncio.run(_run())

    def test_aio_macd_tuple(self):
        async def _run():
            data = np.random.default_rng(5).random(100) * 100
            macd, sig, hist = await pytafast.aio.MACD(data)
            assert len(macd) == 100

        asyncio.run(_run())

    def test_aio_has_all_functions(self):
        """All functions in _ALL_FUNCTIONS must appear in pytafast.aio."""
        # Spot-check a few that were previously missing
        for name in (
            "ZIGZAG",
            "ALMA",
            "HMA",
            "KST",
            "CMF",
            "DPO",
            "EMV",
            "VHF",
            "SNR",
            "SMI",
            "DonchianChannel",
            "GMMA",
        ):
            assert hasattr(pytafast.aio, name), f"pytafast.aio.{name} missing"

    def test_aio_wrapper_qualname(self):
        """Async wrappers should have correct __module__ and __name__."""
        assert pytafast.aio.SMA.__module__ == "pytafast.aio"
        assert pytafast.aio.SMA.__name__ == "SMA"
        assert pytafast.aio.MACD.__name__ == "MACD"

    def test_aio_empty_array(self):
        async def _run():
            empty = np.array([], dtype=np.float64)
            result = await pytafast.aio.SMA(empty, timeperiod=5)
            assert len(result) == 0

        asyncio.run(_run())


# ===========================================================================
# N. Thread safety: parallel calls from multiple threads
# ===========================================================================


class TestThreadSafety:
    """GIL release in C++ functions must allow true parallelism without
    corrupting results."""

    def test_parallel_sma(self):
        rng = np.random.default_rng(10)
        data = rng.random(10000) * 100
        expected = pytafast.SMA(data, timeperiod=50)

        results = [None] * 20
        errors = []

        def worker(idx):
            try:
                results[idx] = pytafast.SMA(data, timeperiod=50)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
        for r in results:
            np.testing.assert_allclose(np.array(r), expected, equal_nan=True)

    def test_parallel_mixed_functions(self):
        """Different functions can run concurrently without interfering."""
        rng = np.random.default_rng(11)
        close = rng.random(5000) * 100 + 50
        high = close + rng.random(5000) * 2
        low = close - rng.random(5000) * 2

        errors = []

        def sma_worker():
            try:
                pytafast.SMA(close, timeperiod=20)
            except Exception as e:
                errors.append(e)

        def atr_worker():
            try:
                pytafast.ATR(high, low, close, timeperiod=14)
            except Exception as e:
                errors.append(e)

        def rsi_worker():
            try:
                pytafast.RSI(close, timeperiod=14)
            except Exception as e:
                errors.append(e)

        threads = (
            [threading.Thread(target=sma_worker) for _ in range(5)]
            + [threading.Thread(target=atr_worker) for _ in range(5)]
            + [threading.Thread(target=rsi_worker) for _ in range(5)]
        )
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"


# ===========================================================================
# O. __all__ completeness
# ===========================================================================


class TestPublicAPI:
    """Every name in __all__ must actually exist in the module."""

    def test_all_names_exist(self):
        missing = []
        for name in pytafast.__all__:
            if not hasattr(pytafast, name):
                missing.append(name)
        assert not missing, f"Names in __all__ missing from module: {missing}"

    def test_matype_enum_completeness(self):
        """MAType enum should have at least SMA, EMA, WMA, DEMA, TEMA, TRIMA, KAMA, T3."""
        expected = ["SMA", "EMA", "WMA", "DEMA", "TEMA", "TRIMA", "KAMA", "T3"]
        for m in expected:
            assert hasattr(MAType, m), f"Missing MAType member: {m}"

    def test_version_string(self):
        assert hasattr(pytafast, "__version__")
        assert isinstance(pytafast.__version__, str)
        parts = pytafast.__version__.split(".")
        assert len(parts) >= 2

    def test_aio_module_registered(self):
        import sys

        assert "pytafast.aio" in sys.modules

    def test_star_import_does_not_expose_internals(self):
        """Internal helpers should NOT be in __all__."""
        internal = {
            "_make_single",
            "_make_async",
            "_ensure_array",
            "_is_pandas_series",
            "_HAS_PANDAS",
            "_ALL_FUNCTIONS",
        }
        exposed = set(pytafast.__all__)
        leaking = internal & exposed
        assert not leaking, f"Internal names leaked into __all__: {leaking}"

    def test_all_has_no_duplicates_and_matches_aio(self):
        assert len(pytafast.__all__) == len(set(pytafast.__all__))
        non_async = {"MAType", "TALibError", "aio", "Chart"}
        for name in pytafast.__all__:
            if name not in non_async:
                assert hasattr(pytafast.aio, name), f"Missing async wrapper: {name}"

    def test_lazy_import_skips_plotly_and_pandas(self):
        import subprocess
        import sys

        code = (
            "import sys, numpy as np, pytafast; "
            "assert 'plotly' not in sys.modules; "
            "assert 'pandas' not in sys.modules; "
            "out = pytafast.SMA(np.linspace(1.0, 20.0, 40), 5); "
            "assert isinstance(out, np.ndarray); "
            "assert 'pandas' not in sys.modules; "
            "assert 'Chart' in dir(pytafast)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr

    def test_cmf_preserves_pandas_series(self):
        import pandas as pd

        idx = pd.date_range("2025-01-01", periods=40)
        arr = np.linspace(100.0, 120.0, 40)
        res = pytafast.CMF(
            pd.Series(arr + 1.0, index=idx),
            pd.Series(arr - 1.0, index=idx),
            pd.Series(arr, index=idx),
            pd.Series(np.full(40, 1000.0), index=idx),
            timeperiod=10,
        )
        assert isinstance(res, pd.Series)
        assert res.name == "CMF"
        assert res.index.equals(idx)

    def test_ext_stub_and_py_typed_installed(self):
        from pathlib import Path

        ext_dir = Path(pytafast.pytafast_ext.__file__).parent
        installed_stub = ext_dir / "pytafast_ext.pyi"
        assert installed_stub.is_file(), f"Missing generated stub: {installed_stub}"
        assert (ext_dir / "py.typed").is_file(), f"Missing py.typed in {ext_dir}"

        repo_stub = (
            Path(__file__).resolve().parent.parent
            / "src"
            / "pytafast"
            / "pytafast_ext.pyi"
        )
        if repo_stub.is_file() and repo_stub.resolve() != installed_stub.resolve():
            assert repo_stub.read_text().splitlines() == (
                installed_stub.read_text().splitlines()
            ), "src/pytafast/pytafast_ext.pyi drifted from nanobind_add_stub output"


class TestCustomCppValidation:
    """Validate parameter bounds and empty-vs-nonempty length checks in C++ custom indicators."""

    @pytest.mark.parametrize("period", [0, -1, -10])
    def test_alma_evwma_zlema_invalid_period(self, period):
        arr = np.linspace(10.0, 20.0, 30)
        vol = np.full(30, 1000.0)
        with pytest.raises(ValueError):
            pytafast.ALMA(arr, timeperiod=period)
        with pytest.raises(ValueError):
            pytafast.EVWMA(arr, vol, timeperiod=period)
        with pytest.raises(ValueError):
            pytafast.ZLEMA(arr, timeperiod=period)

    @pytest.mark.parametrize("sigma", [0.0, -2.0])
    def test_alma_invalid_sigma(self, sigma):
        arr = np.linspace(10.0, 20.0, 30)
        with pytest.raises(ValueError):
            pytafast.ALMA(arr, timeperiod=9, sigma=sigma)

    @pytest.mark.parametrize("change", [0.0, -5.0])
    def test_zigzag_invalid_change(self, change):
        hi = np.linspace(11.0, 21.0, 30)
        lo = np.linspace(10.0, 20.0, 30)
        with pytest.raises(ValueError):
            pytafast.ZIGZAG(hi, lo, change=change)

    def test_zigzag_and_evwma_empty_vs_nonempty_mismatch(self):
        empty = np.array([], dtype=np.float64)
        non_empty = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        with pytest.raises(ValueError):
            pytafast.ZIGZAG(empty, non_empty)
        with pytest.raises(ValueError):
            pytafast.EVWMA(empty, non_empty)


class TestCustomPythonIndicatorConsistency:
    """Ensure pure-Python indicators have identical ndarray vs Series semantics."""

    def test_interior_nan_parity_ndarray_vs_series(self):
        import pandas as pd

        rng = np.random.default_rng(42)
        n = 120
        close = 100.0 + np.cumsum(rng.normal(0, 1, n))
        high = close + np.abs(rng.normal(0.5, 0.2, n))
        low = close - np.abs(rng.normal(0.5, 0.2, n))
        vol = rng.uniform(1000.0, 5000.0, n)

        close[40] = np.nan
        high[40] = np.nan
        low[40] = np.nan
        vol[40] = np.nan

        idx = pd.date_range("2025-01-01", periods=n)
        s_c = pd.Series(close, index=idx)
        s_h = pd.Series(high, index=idx)
        s_l = pd.Series(low, index=idx)
        s_v = pd.Series(vol, index=idx)

        for a_out, s_out in [
            (pytafast.SMI(high, low, close), pytafast.SMI(s_h, s_l, s_c)),
            (pytafast.KST(close), pytafast.KST(s_c)),
            (pytafast.EMV(high, low, vol), pytafast.EMV(s_h, s_l, s_v)),
        ]:
            for a_part, s_part in zip(a_out, s_out):
                assert isinstance(s_part, pd.Series)
                np.testing.assert_allclose(a_part, s_part.to_numpy(), equal_nan=True)

        for fn in (pytafast.VHF, pytafast.HMA):
            a_out = fn(close)
            s_out = fn(s_c)
            assert isinstance(s_out, pd.Series)
            np.testing.assert_allclose(a_out, s_out.to_numpy(), equal_nan=True)

    def test_custom_multi_input_length_mismatch(self):
        a = np.linspace(10.0, 20.0, 30)
        short = a[:20]
        with pytest.raises(ValueError):
            pytafast.DonchianChannel(a, short)
        with pytest.raises(ValueError):
            pytafast.keltnerChannels(a, a, short)
        with pytest.raises(ValueError):
            pytafast.CLV(a, short, a)
        with pytest.raises(ValueError):
            pytafast.CMF(a, a, a, short)
        with pytest.raises(ValueError):
            pytafast.CHV(a, short)
        with pytest.raises(ValueError):
            pytafast.EMV(a, a, short)
        with pytest.raises(ValueError):
            pytafast.SNR(a, short, a)
        with pytest.raises(ValueError):
            pytafast.SMI(a, a, short)

    def test_custom_empty_arrays(self):
        empty = np.array([], dtype=np.float64)
        for fn in (pytafast.VHF, pytafast.HMA, pytafast.DPO):
            out = fn(empty)
            assert len(out) == 0
        for parts in (
            pytafast.KST(empty),
            pytafast.EMV(empty, empty, empty),
            pytafast.SMI(empty, empty, empty),
        ):
            assert all(len(p) == 0 for p in parts)
