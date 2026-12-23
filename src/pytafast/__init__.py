import atexit
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from . import pytafast_ext
from ._core import (
    _ensure_array,
    _is_pandas_series,
    _make_cdl_penetration,
    _make_cdl_standard,
    _make_dual,
    _make_dual_no_params,
    _make_hl,
    _make_hlc,
    _make_math_transform,
    _make_single,
    _make_single_no_params,
    _prepare_input,
    _to_matype_int,
    _wrap_output,
    build_aio_module,
)
from .pytafast_ext import MAType, TALibError

if _TYPE_CHECKING:
    from .plotting import Chart as Chart

__version__ = "0.6.2"

# Public API — controls what `from pytafast import *` exposes
__all__ = [
    # Overlap
    "SMA",
    "EMA",
    "DEMA",
    "KAMA",
    "MA",
    "T3",
    "MAMA",
    "TEMA",
    "TRIMA",
    "WMA",
    "BBANDS",
    "SAR",
    "MIDPOINT",
    "MIDPRICE",
    # Momentum
    "RSI",
    "MACD",
    "MACDEXT",
    "MACDFIX",
    "MOM",
    "ROC",
    "ROCP",
    "ROCR",
    "ROCR100",
    "CMO",
    "APO",
    "PPO",
    "TRIX",
    "ADX",
    "ADXR",
    "CCI",
    "DX",
    "MINUS_DI",
    "MINUS_DM",
    "PLUS_DI",
    "PLUS_DM",
    "WILLR",
    "MFI",
    "STOCH",
    "STOCHF",
    "STOCHRSI",
    "AROON",
    "AROONOSC",
    "ULTOSC",
    "BOP",
    # Volatility
    "ATR",
    "NATR",
    "TRANGE",
    "STDDEV",
    # Volume
    "OBV",
    "AD",
    "ADOSC",
    "CMF",
    "EMV",
    # Statistics
    "BETA",
    "CORREL",
    "LINEARREG",
    "LINEARREG_ANGLE",
    "LINEARREG_INTERCEPT",
    "LINEARREG_SLOPE",
    "TSF",
    "VAR",
    "AVGDEV",
    "MAX",
    "MIN",
    "SUM",
    "MINMAX",
    "MINMAXINDEX",
    # Price Transform
    "AVGPRICE",
    "MEDPRICE",
    "TYPPRICE",
    "WCLPRICE",
    # Math Operators
    "ADD",
    "SUB",
    "MULT",
    "DIV",
    # Math Transforms
    "ACOS",
    "ASIN",
    "ATAN",
    "CEIL",
    "COS",
    "COSH",
    "EXP",
    "FLOOR",
    "LN",
    "LOG10",
    "SIN",
    "SINH",
    "SQRT",
    "TAN",
    "TANH",
    # Cycle
    "HT_DCPERIOD",
    "HT_DCPHASE",
    "HT_PHASOR",
    "HT_SINE",
    "HT_TRENDLINE",
    "HT_TRENDMODE",
    # Custom / R-consistent
    "ZIGZAG",
    "ALMA",
    "EVWMA",
    "ZLEMA",
    "HMA",
    "KST",
    "DonchianChannel",
    "GMMA",
    "keltnerChannels",
    "CLV",
    "CHV",
    "DPO",
    "VHF",
    "SNR",
    "SMI",
    # Types
    "MAType",
    # Async namespace
    "aio",
    # Chart
    "Chart",
    # Candlesticks
    "CDL2CROWS",
    "CDL3BLACKCROWS",
    "CDL3INSIDE",
    "CDL3LINESTRIKE",
    "CDL3OUTSIDE",
    "CDL3STARSINSOUTH",
    "CDL3WHITESOLDIERS",
    "CDLADVANCEBLOCK",
    "CDLBELTHOLD",
    "CDLBREAKAWAY",
    "CDLCLOSINGMARUBOZU",
    "CDLCONCEALBABYSWALL",
    "CDLCOUNTERATTACK",
    "CDLDOJI",
    "CDLDOJISTAR",
    "CDLDRAGONFLYDOJI",
    "CDLENGULFING",
    "CDLGAPSIDESIDEWHITE",
    "CDLGRAVESTONEDOJI",
    "CDLHAMMER",
    "CDLHANGINGMAN",
    "CDLHARAMI",
    "CDLHARAMICROSS",
    "CDLHIGHWAVE",
    "CDLHIKKAKE",
    "CDLHIKKAKEMOD",
    "CDLHOMINGPIGEON",
    "CDLIDENTICAL3CROWS",
    "CDLINNECK",
    "CDLINVERTEDHAMMER",
    "CDLKICKING",
    "CDLKICKINGBYLENGTH",
    "CDLLADDERBOTTOM",
    "CDLLONGLEGGEDDOJI",
    "CDLLONGLINE",
    "CDLMARUBOZU",
    "CDLMATCHINGLOW",
    "CDLONNECK",
    "CDLPIERCING",
    "CDLRICKSHAWMAN",
    "CDLRISEFALL3METHODS",
    "CDLSEPARATINGLINES",
    "CDLSHOOTINGSTAR",
    "CDLSHORTLINE",
    "CDLSPINNINGTOP",
    "CDLSTALLEDPATTERN",
    "CDLSTICKSANDWICH",
    "CDLTAKURI",
    "CDLTASUKIGAP",
    "CDLTHRUSTING",
    "CDLTRISTAR",
    "CDLUNIQUE3RIVER",
    "CDLUPSIDEGAP2CROWS",
    "CDLXSIDEGAP3METHODS",
    "CDLABANDONEDBABY",
    "CDLDARKCLOUDCOVER",
    "CDLEVENINGDOJISTAR",
    "CDLEVENINGSTAR",
    "CDLMATHOLD",
    "CDLMORNINGDOJISTAR",
    "CDLMORNINGSTAR",
    "TALibError",
]

# ===================================================================
# Overlap Studies
# ===================================================================

SMA = _make_single("SMA", 30)
EMA = _make_single("EMA", 30)
DEMA = _make_single("DEMA", 30)
KAMA = _make_single("KAMA", 30)
TEMA = _make_single("TEMA", 30)
TRIMA = _make_single("TRIMA", 30)
WMA = _make_single("WMA", 30)
MIDPOINT = _make_single("MIDPOINT", 14)


def MA(inReal, timeperiod=30, matype=0):
    """Moving Average (generic)."""
    arr, idx = _prepare_input(inReal)
    out = pytafast_ext.MA(arr, timeperiod, _to_matype_int(matype))
    return _wrap_output(out, idx, "MA")


def T3(inReal, timeperiod=5, vfactor=0.7):
    """Triple Exponential Moving Average (T3)."""
    arr, idx = _prepare_input(inReal)
    return _wrap_output(pytafast_ext.T3(arr, timeperiod, vfactor), idx, "T3")


def MAMA(inReal, fastlimit=0.5, slowlimit=0.05):
    """MESA Adaptive Moving Average. Returns: (mama, fama)"""
    arr, idx = _prepare_input(inReal)
    mama_out, fama_out = pytafast_ext.MAMA(arr, fastlimit, slowlimit)
    if idx is not None:
        return _wrap_output(mama_out, idx, "MAMA"), _wrap_output(fama_out, idx, "FAMA")
    return mama_out, fama_out


def BBANDS(inReal, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=MAType.SMA):
    """Bollinger Bands. Returns: (upperband, middleband, lowerband)"""
    arr, idx = _prepare_input(inReal)
    upper, middle, lower = pytafast_ext.BBANDS(
        arr, timeperiod, nbdevup, nbdevdn, _to_matype_int(matype)
    )
    if idx is not None:
        return (
            _wrap_output(upper, idx, "UpperBand"),
            _wrap_output(middle, idx, "MiddleBand"),
            _wrap_output(lower, idx, "LowerBand"),
        )
    return upper, middle, lower


def SAR(inHigh, inLow, acceleration=0.02, maximum=0.2):
    """Parabolic SAR."""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    out = pytafast_ext.SAR(h, low_val, acceleration, maximum)
    return _wrap_output(out, idx, "SAR")


MIDPRICE = _make_hl("MIDPRICE", 14)


# ===================================================================
# Momentum Indicators
# ===================================================================

RSI = _make_single("RSI", 14)
MOM = _make_single("MOM", 10)
ROC = _make_single("ROC", 10)
ROCP = _make_single("ROCP", 10)
ROCR = _make_single("ROCR", 10)
ROCR100 = _make_single("ROCR100", 10)
CMO = _make_single("CMO", 14)
TRIX = _make_single("TRIX", 30)


def APO(inReal, fastperiod=12, slowperiod=26, matype=1):
    """Absolute Price Oscillator."""
    arr, idx = _prepare_input(inReal)
    out = pytafast_ext.APO(arr, fastperiod, slowperiod, _to_matype_int(matype))
    return _wrap_output(out, idx, "APO")


def PPO(inReal, fastperiod=12, slowperiod=26, matype=1):
    """Percentage Price Oscillator."""
    arr, idx = _prepare_input(inReal)
    out = pytafast_ext.PPO(arr, fastperiod, slowperiod, _to_matype_int(matype))
    return _wrap_output(out, idx, "PPO")


def MACD(inReal, fastperiod=12, slowperiod=26, signalperiod=9):
    """Moving Average Convergence/Divergence. Returns: (macd, signal, hist)"""
    arr, idx = _prepare_input(inReal)
    macd, signal, hist = pytafast_ext.MACD(arr, fastperiod, slowperiod, signalperiod)
    if idx is not None:
        return (
            _wrap_output(macd, idx, "MACD"),
            _wrap_output(signal, idx, "MACD_Signal"),
            _wrap_output(hist, idx, "MACD_Hist"),
        )
    return macd, signal, hist


def MACDEXT(
    inReal,
    fastperiod=12,
    fastmatype=0,
    slowperiod=26,
    slowmatype=0,
    signalperiod=9,
    signalmatype=0,
):
    """MACD with controllable MA type."""
    arr, idx = _prepare_input(inReal)
    macd, signal, hist = pytafast_ext.MACDEXT(
        arr,
        fastperiod,
        _to_matype_int(fastmatype),
        slowperiod,
        _to_matype_int(slowmatype),
        signalperiod,
        _to_matype_int(signalmatype),
    )
    if idx is not None:
        return (
            _wrap_output(macd, idx, "MACD"),
            _wrap_output(signal, idx, "MACDSignal"),
            _wrap_output(hist, idx, "MACDHist"),
        )
    return macd, signal, hist


def MACDFIX(inReal, signalperiod=9):
    """MACD Fix 12/26."""
    arr, idx = _prepare_input(inReal)
    macd, signal, hist = pytafast_ext.MACDFIX(arr, signalperiod)
    if idx is not None:
        return (
            _wrap_output(macd, idx, "MACD"),
            _wrap_output(signal, idx, "MACDSignal"),
            _wrap_output(hist, idx, "MACDHist"),
        )
    return macd, signal, hist


def STOCH(
    inHigh,
    inLow,
    inClose,
    fastk_period=5,
    slowk_period=3,
    slowk_matype=MAType.SMA,
    slowd_period=3,
    slowd_matype=MAType.SMA,
):
    """Stochastic. Returns: (slowk, slowd)"""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    slowk, slowd = pytafast_ext.STOCH(
        h,
        low_val,
        c,
        fastk_period,
        slowk_period,
        _to_matype_int(slowk_matype),
        slowd_period,
        _to_matype_int(slowd_matype),
    )
    if idx is not None:
        return _wrap_output(slowk, idx, "SlowK"), _wrap_output(slowd, idx, "SlowD")
    return slowk, slowd


def STOCHF(inHigh, inLow, inClose, fastk_period=5, fastd_period=3, fastd_matype=0):
    """Stochastic Fast."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    fastk, fastd = pytafast_ext.STOCHF(
        h, low_val, c, fastk_period, fastd_period, _to_matype_int(fastd_matype)
    )
    if idx is not None:
        return _wrap_output(fastk, idx, "FastK"), _wrap_output(fastd, idx, "FastD")
    return fastk, fastd


def STOCHRSI(inReal, timeperiod=14, fastk_period=5, fastd_period=3, fastd_matype=0):
    """Stochastic RSI."""
    arr, idx = _prepare_input(inReal)
    fastk, fastd = pytafast_ext.STOCHRSI(
        arr, timeperiod, fastk_period, fastd_period, _to_matype_int(fastd_matype)
    )
    if idx is not None:
        return _wrap_output(fastk, idx, "FastK"), _wrap_output(fastd, idx, "FastD")
    return fastk, fastd


ADX = _make_hlc("ADX", 14)
ADXR = _make_hlc("ADXR", 14)
CCI = _make_hlc("CCI", 14)
DX = _make_hlc("DX", 14)
MINUS_DI = _make_hlc("MINUS_DI", 14)
PLUS_DI = _make_hlc("PLUS_DI", 14)
WILLR = _make_hlc("WILLR", 14)

MINUS_DM = _make_hl("MINUS_DM", 14)
PLUS_DM = _make_hl("PLUS_DM", 14)

AROONOSC = _make_hl("AROONOSC", 14)


def AROON(inHigh, inLow, timeperiod=14):
    """Aroon. Returns: (aroondown, aroonup)"""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    down, up = pytafast_ext.AROON(h, low_val, timeperiod)
    if idx is not None:
        return (
            _wrap_output(down, idx, "AROON_DOWN"),
            _wrap_output(up, idx, "AROON_UP"),
        )
    return down, up


def MFI(inHigh, inLow, inClose, inVolume, timeperiod=14):
    """Money Flow Index."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    v = _ensure_array(inVolume)
    return _wrap_output(pytafast_ext.MFI(h, low_val, c, v, timeperiod), idx, "MFI")


def ULTOSC(inHigh, inLow, inClose, timeperiod1=7, timeperiod2=14, timeperiod3=28):
    """Ultimate Oscillator."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    out = pytafast_ext.ULTOSC(h, low_val, c, timeperiod1, timeperiod2, timeperiod3)
    return _wrap_output(out, idx, "ULTOSC")


def BOP(inOpen, inHigh, inLow, inClose):
    """Balance Of Power."""
    o = _ensure_array(inOpen)
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    return _wrap_output(pytafast_ext.BOP(o, h, low_val, c), idx, "BOP")


# ===================================================================
# Volatility
# ===================================================================

ATR = _make_hlc("ATR", 14)
NATR = _make_hlc("NATR", 14)


def TRANGE(inHigh, inLow, inClose):
    """True Range."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    return _wrap_output(pytafast_ext.TRANGE(h, low_val, c), idx, "TRANGE")


def STDDEV(inReal, timeperiod=5, nbdev=1.0):
    """Standard Deviation."""
    arr, idx = _prepare_input(inReal)
    return _wrap_output(pytafast_ext.STDDEV(arr, timeperiod, nbdev), idx, "STDDEV")


# ===================================================================
# Volume
# ===================================================================

OBV = _make_dual_no_params("OBV")


def AD(inHigh, inLow, inClose, inVolume):
    """Chaikin A/D Line."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    v = _ensure_array(inVolume)
    return _wrap_output(pytafast_ext.AD(h, low_val, c, v), idx, "AD")


def ADOSC(inHigh, inLow, inClose, inVolume, fastperiod=3, slowperiod=10):
    """Chaikin A/D Oscillator."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    v = _ensure_array(inVolume)
    out = pytafast_ext.ADOSC(h, low_val, c, v, fastperiod, slowperiod)
    return _wrap_output(out, idx, "ADOSC")


# ===================================================================
# Price Transform
# ===================================================================


def AVGPRICE(inOpen, inHigh, inLow, inClose):
    """Average Price."""
    o = _ensure_array(inOpen)
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    return _wrap_output(pytafast_ext.AVGPRICE(o, h, low_val, c), idx, "AVGPRICE")


MEDPRICE = _make_dual_no_params("MEDPRICE")


def TYPPRICE(inHigh, inLow, inClose):
    """Typical Price."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    return _wrap_output(pytafast_ext.TYPPRICE(h, low_val, c), idx, "TYPPRICE")


def WCLPRICE(inHigh, inLow, inClose):
    """Weighted Close Price."""
    h = _ensure_array(inHigh)
    low_val = _ensure_array(inLow)
    c, idx = _prepare_input(inClose)
    return _wrap_output(pytafast_ext.WCLPRICE(h, low_val, c), idx, "WCLPRICE")


# ===================================================================
# Statistics
# ===================================================================

BETA = _make_dual("BETA", 5)
CORREL = _make_dual("CORREL", 30)
LINEARREG = _make_single("LINEARREG", 14)
LINEARREG_ANGLE = _make_single("LINEARREG_ANGLE", 14)
LINEARREG_INTERCEPT = _make_single("LINEARREG_INTERCEPT", 14)
LINEARREG_SLOPE = _make_single("LINEARREG_SLOPE", 14)
TSF = _make_single("TSF", 14)
AVGDEV = _make_single("AVGDEV", 14)
MAX = _make_single("MAX", 30)
MIN = _make_single("MIN", 30)
SUM = _make_single("SUM", 30)


def VAR(inReal, timeperiod=5, nbdev=1.0):
    """Variance."""
    arr, idx = _prepare_input(inReal)
    return _wrap_output(pytafast_ext.VAR(arr, timeperiod, nbdev), idx, "VAR")


def MINMAX(inReal, timeperiod=30):
    """Lowest and highest values over a specified period."""
    arr, idx = _prepare_input(inReal)
    out_min, out_max = pytafast_ext.MINMAX(arr, timeperiod)
    if idx is not None:
        return _wrap_output(out_min, idx, "min"), _wrap_output(out_max, idx, "max")
    return out_min, out_max


def MINMAXINDEX(inReal, timeperiod=30):
    """Indexes of lowest and highest values over a specified period."""
    arr, idx = _prepare_input(inReal)
    out_minidx, out_maxidx = pytafast_ext.MINMAXINDEX(arr, timeperiod)
    if idx is not None:
        return (
            _wrap_output(out_minidx, idx, "minidx"),
            _wrap_output(out_maxidx, idx, "maxidx"),
        )
    return out_minidx, out_maxidx


# ===================================================================
# Math Operators
# ===================================================================

ADD = _make_dual_no_params("ADD")
SUB = _make_dual_no_params("SUB")
MULT = _make_dual_no_params("MULT")
DIV = _make_dual_no_params("DIV")


# ===================================================================
# Math Transforms
# ===================================================================

ACOS = _make_math_transform("ACOS")
ASIN = _make_math_transform("ASIN")
ATAN = _make_math_transform("ATAN")
CEIL = _make_math_transform("CEIL")
COS = _make_math_transform("COS")
COSH = _make_math_transform("COSH")
EXP = _make_math_transform("EXP")
FLOOR = _make_math_transform("FLOOR")
LN = _make_math_transform("LN")
LOG10 = _make_math_transform("LOG10")
SIN = _make_math_transform("SIN")
SINH = _make_math_transform("SINH")
SQRT = _make_math_transform("SQRT")
TAN = _make_math_transform("TAN")
TANH = _make_math_transform("TANH")


# ===================================================================
# Cycle Indicators
# ===================================================================

HT_DCPERIOD = _make_single_no_params("HT_DCPERIOD")
HT_DCPHASE = _make_single_no_params("HT_DCPHASE")
HT_TRENDLINE = _make_single_no_params("HT_TRENDLINE")
HT_TRENDMODE = _make_single_no_params("HT_TRENDMODE")


def HT_PHASOR(inReal):
    """Hilbert Transform - Phasor Components."""
    arr, idx = _prepare_input(inReal)
    inphase, quadrature = pytafast_ext.HT_PHASOR(arr)
    if idx is not None:
        return (
            _wrap_output(inphase, idx, "inphase"),
            _wrap_output(quadrature, idx, "quadrature"),
        )
    return inphase, quadrature


def HT_SINE(inReal):
    """Hilbert Transform - SineWave."""
    arr, idx = _prepare_input(inReal)
    sine, leadsine = pytafast_ext.HT_SINE(arr)
    if idx is not None:
        return (
            _wrap_output(sine, idx, "sine"),
            _wrap_output(leadsine, idx, "leadsine"),
        )
    return sine, leadsine


# ===================================================================
# Candlestick Patterns
# ===================================================================

_CDL_STANDARD = [
    "CDL2CROWS",
    "CDL3BLACKCROWS",
    "CDL3INSIDE",
    "CDL3LINESTRIKE",
    "CDL3OUTSIDE",
    "CDL3STARSINSOUTH",
    "CDL3WHITESOLDIERS",
    "CDLADVANCEBLOCK",
    "CDLBELTHOLD",
    "CDLBREAKAWAY",
    "CDLCLOSINGMARUBOZU",
    "CDLCONCEALBABYSWALL",
    "CDLCOUNTERATTACK",
    "CDLDOJI",
    "CDLDOJISTAR",
    "CDLDRAGONFLYDOJI",
    "CDLENGULFING",
    "CDLGAPSIDESIDEWHITE",
    "CDLGRAVESTONEDOJI",
    "CDLHAMMER",
    "CDLHANGINGMAN",
    "CDLHARAMI",
    "CDLHARAMICROSS",
    "CDLHIGHWAVE",
    "CDLHIKKAKE",
    "CDLHIKKAKEMOD",
    "CDLHOMINGPIGEON",
    "CDLIDENTICAL3CROWS",
    "CDLINNECK",
    "CDLINVERTEDHAMMER",
    "CDLKICKING",
    "CDLKICKINGBYLENGTH",
    "CDLLADDERBOTTOM",
    "CDLLONGLEGGEDDOJI",
    "CDLLONGLINE",
    "CDLMARUBOZU",
    "CDLMATCHINGLOW",
    "CDLONNECK",
    "CDLPIERCING",
    "CDLRICKSHAWMAN",
    "CDLRISEFALL3METHODS",
    "CDLSEPARATINGLINES",
    "CDLSHOOTINGSTAR",
    "CDLSHORTLINE",
    "CDLSPINNINGTOP",
    "CDLSTALLEDPATTERN",
    "CDLSTICKSANDWICH",
    "CDLTAKURI",
    "CDLTASUKIGAP",
    "CDLTHRUSTING",
    "CDLTRISTAR",
    "CDLUNIQUE3RIVER",
    "CDLUPSIDEGAP2CROWS",
    "CDLXSIDEGAP3METHODS",
]

_CDL_PENETRATION = {
    "CDLABANDONEDBABY": 0.3,
    "CDLDARKCLOUDCOVER": 0.5,
    "CDLEVENINGDOJISTAR": 0.3,
    "CDLEVENINGSTAR": 0.3,
    "CDLMATHOLD": 0.5,
    "CDLMORNINGDOJISTAR": 0.3,
    "CDLMORNINGSTAR": 0.3,
}


for _name in _CDL_STANDARD:
    globals()[_name] = _make_cdl_standard(_name)

for _name, _pen in _CDL_PENETRATION.items():
    globals()[_name] = _make_cdl_penetration(_name, _pen)


def ZIGZAG(inHigh, inLow, change=10.0, percent=True):
    """ZigZag indicator."""
    h, idx = _prepare_input(inHigh)
    low_val = _ensure_array(inLow)
    return _wrap_output(pytafast_ext.ZIGZAG(h, low_val, change, percent), idx, "ZIGZAG")


def ALMA(inReal, timeperiod=9, offset=0.85, sigma=6.0):
    """Arnaud Legoux Moving Average."""
    arr, idx = _prepare_input(inReal)
    return _wrap_output(pytafast_ext.ALMA(arr, timeperiod, offset, sigma), idx, "ALMA")


def EVWMA(inReal, inVolume, timeperiod=30):
    """Elastic Volume Weighted Moving Average."""
    r, idx = _prepare_input(inReal)
    v = _ensure_array(inVolume)
    return _wrap_output(pytafast_ext.EVWMA(r, v, timeperiod), idx, "EVWMA")


def ZLEMA(inReal, timeperiod=30):
    """Zero Lag Exponential Moving Average."""
    arr, idx = _prepare_input(inReal)
    return _wrap_output(pytafast_ext.ZLEMA(arr, timeperiod), idx, "ZLEMA")


# ===================================================================
# R-consistent Indicators (Migrated from TTR/quantmod)
# ===================================================================

from ._custom import (  # noqa: E402
    CHV,
    CLV,
    CMF,
    DPO,
    EMV,
    GMMA,
    HMA,
    KST,
    SMI,
    SNR,
    VHF,
    DonchianChannel,
    keltnerChannels,
)


# ===================================================================
# Async wrappers — built as a virtual submodule `pytafast.aio`
# ===================================================================

_NON_ASYNC_EXPORTS = frozenset({"MAType", "TALibError", "aio", "Chart"})
aio = build_aio_module(globals(), __all__, _NON_ASYNC_EXPORTS)


def __getattr__(name: str) -> _Any:
    if name == "Chart":
        from .plotting import Chart

        globals()["Chart"] = Chart
        return Chart
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


# ===================================================================
# Initialize TA-Lib context
# ===================================================================


def _safe_shutdown():
    try:
        pytafast_ext.shutdown()
    except Exception:
        pass


pytafast_ext.initialize()
atexit.register(_safe_shutdown)
