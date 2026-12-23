import asyncio as _asyncio
import functools as _functools
import sys as _sys
import types as _types
from typing import Any as _Any

import numpy as np

from . import pytafast_ext
from .pytafast_ext import MAType

# Zero-import pandas detection: avoids importing pandas unless caller already loaded it
_pd: _Any = None


def _get_pandas() -> _Any:
    pd_mod = _pd
    if pd_mod is None:
        pd_mod = _sys.modules.get("pandas")
        if pd_mod is not None:
            globals()["_pd"] = pd_mod
    return pd_mod


def _is_pandas_series(obj: _Any) -> bool:
    if type(obj) is np.ndarray:
        return False
    pd_mod = _get_pandas()
    if pd_mod is None:
        return False
    return isinstance(obj, pd_mod.Series)


def _ensure_array(x: _Any) -> np.ndarray:
    """Fast-path: skip np.ascontiguousarray when already float64 C-contiguous."""
    if type(x) is not np.ndarray and _is_pandas_series(x):
        x = x.to_numpy()
    if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.flags["C_CONTIGUOUS"]:
        return x
    return np.ascontiguousarray(x, dtype=np.float64)


def _prepare_input(x: _Any) -> tuple[np.ndarray, _Any]:
    """Single-pass input normalization returning (contiguous float64 ndarray, pandas Index | None)."""
    if type(x) is np.ndarray:
        if x.dtype == np.float64 and x.flags["C_CONTIGUOUS"]:
            return x, None
        return np.ascontiguousarray(x, dtype=np.float64), None

    pd_mod = _get_pandas()
    if pd_mod is not None and isinstance(x, pd_mod.Series):
        idx = x.index
        raw = x.to_numpy()
        if (
            isinstance(raw, np.ndarray)
            and raw.dtype == np.float64
            and raw.flags["C_CONTIGUOUS"]
        ):
            return raw, idx
        return np.ascontiguousarray(raw, dtype=np.float64), idx

    if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.flags["C_CONTIGUOUS"]:
        return x, None
    return np.ascontiguousarray(x, dtype=np.float64), None


def _wrap_output(out: np.ndarray, index: _Any, name: str | None = None) -> _Any:
    if index is not None:
        return _get_pandas().Series(out, index=index, name=name)
    return out


def _check_lengths(func_name: str, *arrays: np.ndarray) -> None:
    if not arrays:
        return
    expected = len(arrays[0])
    for arr in arrays[1:]:
        if len(arr) != expected:
            raise ValueError(f"{func_name}: input array lengths must match")


def _to_matype_int(matype: _Any) -> int:
    return int(matype.value) if isinstance(matype, MAType) else int(matype)


def _apply_on_valid(arr: np.ndarray, fn: _Any) -> _Any:
    """Apply a TA-Lib/NumPy function over non-NaN entries without shifting interior NaNs."""
    if len(arr) == 0:
        res = fn(arr)
        if isinstance(res, tuple):
            return tuple(np.empty(0, dtype=np.float64) for _ in res)
        return np.empty(0, dtype=np.float64)

    valid = ~np.isnan(arr)
    if not np.any(valid):
        probe = fn(np.empty(0, dtype=np.float64))
        if isinstance(probe, tuple):
            return tuple(np.full_like(arr, np.nan, dtype=np.float64) for _ in probe)
        return np.full_like(arr, np.nan, dtype=np.float64)

    res = fn(arr[valid])
    if isinstance(res, tuple):
        outs = []
        for part in res:
            buf = np.full_like(arr, np.nan, dtype=np.float64)
            buf[valid] = part
            outs.append(buf)
        return tuple(outs)

    buf = np.full_like(arr, np.nan, dtype=np.float64)
    buf[valid] = res
    return buf


# ===================================================================
# Factory functions — single-pass input preparation & Series wrapping
# ===================================================================


def _make_single(name: str, default_timeperiod: int):
    """Factory for single-input indicators: f(inReal, timeperiod=N)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inReal, timeperiod=default_timeperiod):
        arr, idx = _prepare_input(inReal)
        return _wrap_output(ext_fn(arr, timeperiod), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_single_no_params(name: str):
    """Factory for single-input, no-param indicators: f(inReal)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inReal):
        arr, idx = _prepare_input(inReal)
        return _wrap_output(ext_fn(arr), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_hlc(name: str, default_timeperiod: int):
    """Factory for HLC indicators: f(inHigh, inLow, inClose, timeperiod=N)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inHigh, inLow, inClose, timeperiod=default_timeperiod):
        h = _ensure_array(inHigh)
        low_val = _ensure_array(inLow)
        c, idx = _prepare_input(inClose)
        return _wrap_output(ext_fn(h, low_val, c, timeperiod), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_hl(name: str, default_timeperiod: int):
    """Factory for HL indicators: f(inHigh, inLow, timeperiod=N)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inHigh, inLow, timeperiod=default_timeperiod):
        h, idx = _prepare_input(inHigh)
        low_val = _ensure_array(inLow)
        return _wrap_output(ext_fn(h, low_val, timeperiod), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_dual(name: str, default_timeperiod: int):
    """Factory for dual-input indicators: f(inReal0, inReal1, timeperiod=N)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inReal0, inReal1, timeperiod=default_timeperiod):
        a0, idx = _prepare_input(inReal0)
        a1 = _ensure_array(inReal1)
        return _wrap_output(ext_fn(a0, a1, timeperiod), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_dual_no_params(name: str):
    """Factory for dual-input, no-param: f(inReal0, inReal1)"""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inReal0, inReal1):
        a0, idx = _prepare_input(inReal0)
        a1 = _ensure_array(inReal1)
        return _wrap_output(ext_fn(a0, a1), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"{name} indicator."
    return wrapper


def _make_math_transform(name: str):
    """Factory for single-input math transform wrappers."""
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inReal):
        arr, idx = _prepare_input(inReal)
        return _wrap_output(ext_fn(arr), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"Vector {name}."
    return wrapper


def _make_cdl_standard(name: str):
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inOpen, inHigh, inLow, inClose):
        o = _ensure_array(inOpen)
        h = _ensure_array(inHigh)
        low_val = _ensure_array(inLow)
        c, idx = _prepare_input(inClose)
        return _wrap_output(ext_fn(o, h, low_val, c), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"Candlestick Pattern: {name}"
    return wrapper


def _make_cdl_penetration(name: str, default_pen: float):
    ext_fn = getattr(pytafast_ext, name)

    def wrapper(inOpen, inHigh, inLow, inClose, penetration=default_pen):
        o = _ensure_array(inOpen)
        h = _ensure_array(inHigh)
        low_val = _ensure_array(inLow)
        c, idx = _prepare_input(inClose)
        return _wrap_output(ext_fn(o, h, low_val, c, penetration), idx, name)

    wrapper.__name__ = name
    wrapper.__doc__ = f"Candlestick Pattern: {name}"
    return wrapper


def _make_async(sync_fn):
    @_functools.wraps(sync_fn)
    async def wrapper(*args, **kwargs):
        return await _asyncio.to_thread(sync_fn, *args, **kwargs)

    wrapper.__module__ = "pytafast.aio"
    return wrapper


def build_aio_module(
    namespace: dict[str, _Any],
    export_names: list[str],
    non_async_exports: frozenset[str],
) -> _types.ModuleType:
    """Build and register the virtual `pytafast.aio` submodule."""
    aio_mod = _types.ModuleType("pytafast.aio")
    aio_mod.__doc__ = """Async wrappers for all pytafast functions via asyncio.to_thread.

Usage:
    import pytafast
    result = await pytafast.aio.SMA(close, timeperiod=20)
"""
    for fn_name in export_names:
        if fn_name not in non_async_exports:
            setattr(aio_mod, fn_name, _make_async(namespace[fn_name]))
    _sys.modules["pytafast.aio"] = aio_mod
    return aio_mod
