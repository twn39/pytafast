import numpy as np

from . import pytafast_ext
from ._core import (
    _apply_on_valid,
    _check_lengths,
    _ensure_array,
    _prepare_input,
    _wrap_output,
)


def DonchianChannel(inHigh, inLow, timeperiod=10):
    """Donchian Channel. Returns: (upper, middle, lower)"""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    _check_lengths("DonchianChannel", h, low_val)
    upper = pytafast_ext.MAX(h, timeperiod)
    lower = pytafast_ext.MIN(low_val, timeperiod)
    middle = (upper + lower) / 2.0
    if idx is not None:
        return (
            _wrap_output(upper, idx, "MAX"),
            _wrap_output(middle, idx, None),
            _wrap_output(lower, idx, "MIN"),
        )
    return upper, middle, lower


def GMMA(inReal):
    """Guppy Multiple Moving Average. Returns a tuple of 12 EMA series."""
    arr, idx = _prepare_input(inReal)
    periods = (3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60)
    outs = tuple(pytafast_ext.EMA(arr, p) for p in periods)
    if idx is not None:
        return tuple(_wrap_output(out, idx, "EMA") for out in outs)
    return outs


def KST(
    inReal,
    nROC1=10,
    nROC2=15,
    nROC3=20,
    nROC4=30,
    nAvg1=10,
    nAvg2=10,
    nAvg3=10,
    nAvg4=15,
    nSig=9,
):
    """Know Sure Thing (KST). Returns: (kst, signal)"""
    arr, idx = _prepare_input(inReal)

    def _smooth_roc(n_roc, n_avg):
        r = pytafast_ext.ROC(arr, n_roc)
        return _apply_on_valid(r, lambda x: pytafast_ext.SMA(x, n_avg))

    sr1 = _smooth_roc(nROC1, nAvg1)
    sr2 = _smooth_roc(nROC2, nAvg2)
    sr3 = _smooth_roc(nROC3, nAvg3)
    sr4 = _smooth_roc(nROC4, nAvg4)
    kst = sr1 * 1 + sr2 * 2 + sr3 * 3 + sr4 * 4
    signal = _apply_on_valid(kst, lambda x: pytafast_ext.SMA(x, nSig))
    if idx is not None:
        return _wrap_output(kst, idx, None), _wrap_output(signal, idx, None)
    return kst, signal


def HMA(inReal, timeperiod=20):
    """Hull Moving Average."""
    arr, idx = _prepare_input(inReal)
    half_n = timeperiod // 2
    sqrt_n = int(np.sqrt(timeperiod))
    w1 = pytafast_ext.WMA(arr, half_n)
    w2 = pytafast_ext.WMA(arr, timeperiod)
    diff = 2.0 * w1 - w2
    out = _apply_on_valid(diff, lambda x: pytafast_ext.WMA(x, sqrt_n))
    return _wrap_output(out, idx, "HMA")


def keltnerChannels(inHigh, inLow, inClose, timeperiod=20, atr_mult=2.0):
    """Keltner Channels. Returns: (upper, middle, lower)"""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    _check_lengths("keltnerChannels", h, low_val, c)
    tp = (h + low_val + c) / 3.0
    middle = pytafast_ext.EMA(tp, timeperiod)
    atr = pytafast_ext.ATR(h, low_val, c, timeperiod)
    upper = middle + atr_mult * atr
    lower = middle - atr_mult * atr
    if idx is not None:
        return (
            _wrap_output(upper, idx, "upper"),
            _wrap_output(middle, idx, "middle"),
            _wrap_output(lower, idx, "lower"),
        )
    return upper, middle, lower


def CLV(inHigh, inLow, inClose):
    """Close Location Value."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    _check_lengths("CLV", h, low_val, c)
    den = h - low_val
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(den != 0.0, ((c - low_val) - (h - c)) / den, 0.0)
    clv = np.where(np.isfinite(clv), clv, 0.0)
    return _wrap_output(clv, idx, "CLV")


def CMF(inHigh, inLow, inClose, inVolume, timeperiod=20):
    """Chaikin Money Flow."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    v = _ensure_array(inVolume)
    _check_lengths("CMF", h, low_val, c, v)
    clv = CLV(h, low_val, c)
    vol_clv = clv * v
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pytafast_ext.SUM(vol_clv, timeperiod) / pytafast_ext.SUM(v, timeperiod)
    return _wrap_output(out, idx, "CMF")


def CHV(inHigh, inLow, timeperiod=10):
    """Chaikin Volatility (percentage ROC of EMA(High - Low))."""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    _check_lengths("CHV", h, low_val)
    ema_hl = pytafast_ext.EMA(h - low_val, timeperiod)
    out = _apply_on_valid(ema_hl, lambda x: pytafast_ext.ROC(x, timeperiod))
    return _wrap_output(out, idx, "CHV")


def DPO(inReal, timeperiod=10):
    """Detrended Price Oscillator."""
    arr, idx = _prepare_input(inReal)
    shift = timeperiod // 2 + 1
    ma = pytafast_ext.SMA(arr, timeperiod)
    res = np.full_like(arr, np.nan)
    if len(ma) > shift:
        res[:-shift] = arr[:-shift] - ma[shift:]
    return _wrap_output(res, idx, "DPO")


def EMV(inHigh, inLow, inVolume, timeperiod=9, vol_divisor=10000.0):
    """Arms' Ease of Movement Value. Returns: (emv, smoothed_emv)"""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    v = _ensure_array(inVolume)
    _check_lengths("EMV", h, low_val, v)
    mid = (h + low_val) / 2.0
    mid_move = (
        np.empty(0, dtype=np.float64) if len(mid) == 0 else np.diff(mid, prepend=np.nan)
    )
    hl_diff = h - low_val
    with np.errstate(divide="ignore", invalid="ignore"):
        box_ratio = np.where(hl_diff == 0, np.nan, (v / vol_divisor) / hl_diff)
        emv = np.where(
            (box_ratio == 0) | np.isnan(box_ratio), np.nan, mid_move / box_ratio
        )
    ma_emv = _apply_on_valid(emv, lambda x: pytafast_ext.SMA(x, timeperiod))
    if idx is not None:
        return _wrap_output(emv, idx, "emv"), _wrap_output(ma_emv, idx, "maEMV")
    return emv, ma_emv


def VHF(inReal, timeperiod=28):
    """Vertical Horizontal Filter."""
    arr, idx = _prepare_input(inReal)
    hmax = pytafast_ext.MAX(arr, timeperiod)
    lmin = pytafast_ext.MIN(arr, timeperiod)
    diff = (
        np.empty(0, dtype=np.float64)
        if len(arr) == 0
        else np.abs(np.diff(arr, prepend=np.nan))
    )
    vol = _apply_on_valid(diff, lambda x: pytafast_ext.SUM(x, timeperiod))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (hmax - lmin) / vol
    return _wrap_output(out, idx, "VHF")


def SNR(inHigh, inLow, inClose, timeperiod=14):
    """Signal to Noise Ratio."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    _check_lengths("SNR", h, low_val, c)
    atr_out = pytafast_ext.ATR(h, low_val, c, timeperiod)
    change = np.full_like(c, np.nan)
    if timeperiod > 0 and len(c) > timeperiod:
        change[timeperiod:] = np.abs(c[timeperiod:] - c[:-timeperiod])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = change / atr_out
    return _wrap_output(out, idx, "SNR")


def SMI(inHigh, inLow, inClose, n=13, nFast=2, nSlow=25, nSig=9):
    """Stochastic Momentum Index. Returns: (smi, signal)"""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    _check_lengths("SMI", h, low_val, c)
    hmax = pytafast_ext.MAX(h, n)
    lmin = pytafast_ext.MIN(low_val, n)
    hl_diff = hmax - lmin
    c_diff = c - (hmax + lmin) / 2.0

    def _double_smooth(x):
        s1 = _apply_on_valid(x, lambda a: pytafast_ext.EMA(a, nSlow))
        return _apply_on_valid(s1, lambda a: pytafast_ext.EMA(a, nFast))

    num = _double_smooth(c_diff)
    den = _double_smooth(hl_diff)
    with np.errstate(divide="ignore", invalid="ignore"):
        smi = 100.0 * np.where(den != 0, num / (den / 2.0), 0.0)
    signal = _apply_on_valid(smi, lambda a: pytafast_ext.EMA(a, nSig))
    if idx is not None:
        return _wrap_output(smi, idx, "SMI"), _wrap_output(signal, idx, "EMA")
    return smi, signal
