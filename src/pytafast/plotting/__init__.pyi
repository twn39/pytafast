# src/pytafast/plotting/__init__.pyi
from typing import Any, TypeVar

import pandas as pd

T = TypeVar("T", bound="Chart")

class Chart:
    df: pd.DataFrame
    dt: Any
    O: Any
    H: Any
    L: Any
    C: Any
    V: Any
    main_traces: list
    subplots: list
    shapes: list
    title: str
    theme: str

    def __init__(
        self,
        df: pd.DataFrame,
        date_col: str = ...,
        open_col: str = ...,
        high_col: str = ...,
        low_col: str = ...,
        close_col: str = ...,
        vol_col: str = ...,
        title: str = ...,
        theme: str = ...,
    ) -> None: ...
    def set_title(self: T, title: str) -> T: ...
    def set_theme(self: T, theme_name: str) -> T: ...
    def hide_gaps(
        self: T,
        weekends: bool = ...,
        holidays: Any = ...,
        rangebreaks: Any = ...,
    ) -> T: ...
    def add_candlestick(self: T, name: str = ...) -> T: ...
    def add_line(self: T, name: str = ..., color: str | None = ...) -> T: ...
    def add_volume(self: T, height: float = ...) -> T: ...
    def add_shading(self: T, start: Any, end: Any, color: str = ...) -> T: ...
    def add_hline(self: T, y: float, color: str = ..., dash: str = ...) -> T: ...
    def add_vline(self: T, x: Any, color: str = ..., dash: str = ...) -> T: ...
    def add_last(self: T, color: str = ...) -> T: ...
    def add_points(
        self: T,
        x: Any,
        y: Any,
        name: str = ...,
        color: str | None = ...,
        symbol: str = ...,
        size: int = ...,
    ) -> T: ...
    def add_text(
        self: T,
        x: Any,
        y: Any,
        text: Any,
        color: str | None = ...,
        position: str = ...,
    ) -> T: ...
    def add_indicator(
        self: T, indicator_fn: Any, *args: Any, plotter: Any = ..., **kwargs: Any
    ) -> T: ...
    def render(self) -> Any: ...
    def show(self) -> None: ...
    def save_html(self, filename: str = ...) -> None: ...
    def save_image(self, filename: str = ..., w: int = ..., h: int = ...) -> None: ...

    # Dynamic Indicators for Autocomplete
    def add_sma(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_ema(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_wma(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_dema(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_tema(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_kama(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_hma(
        self: T, timeperiod: int = ..., color: str = ..., **kwargs: Any
    ) -> T: ...
    def add_alma(
        self: T,
        timeperiod: int = ...,
        offset: float = ...,
        sigma: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_zlema(self: T, timeperiod: int = ..., **kwargs: Any) -> T: ...
    def add_evwma(self: T, timeperiod: int = ..., **kwargs: Any) -> T: ...
    def add_zigzag(
        self: T, change: float = ..., percent: bool = ..., **kwargs: Any
    ) -> T: ...
    def add_sar(
        self: T, acceleration: float = ..., maximum: float = ..., **kwargs: Any
    ) -> T: ...
    def add_bbands(
        self: T,
        timeperiod: int = ...,
        nbdevup: float = ...,
        nbdevdn: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_keltner(
        self: T, timeperiod: int = ..., atr_mult: float = ..., **kwargs: Any
    ) -> T: ...
    def add_keltnerchannels(
        self: T, timeperiod: int = ..., atr_mult: float = ..., **kwargs: Any
    ) -> T: ...
    def add_donchian(self: T, timeperiod: int = ..., **kwargs: Any) -> T: ...
    def add_donchianchannel(self: T, timeperiod: int = ..., **kwargs: Any) -> T: ...
    def add_ichimoku(
        self: T, n1: int = ..., n2: int = ..., n3: int = ..., **kwargs: Any
    ) -> T: ...
    def add_rsi(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_cmo(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_macd(
        self: T,
        fastperiod: int = ...,
        slowperiod: int = ...,
        signalperiod: int = ...,
        height: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_stoch(
        self: T,
        fastk_period: int = ...,
        slowk_period: int = ...,
        slowd_period: int = ...,
        height: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_aroon(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_smi(
        self: T,
        n: int = ...,
        nFast: int = ...,
        nSlow: int = ...,
        nSig: int = ...,
        height: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_kst(self: T, height: float = ..., **kwargs: Any) -> T: ...
    def add_tdi(self: T, n: int = ..., height: float = ..., **kwargs: Any) -> T: ...
    def add_willr(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_cci(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_adx(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_mom(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_momentum(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_mfi(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_emv(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_cmf(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_adosc(
        self: T,
        fastperiod: int = ...,
        slowperiod: int = ...,
        height: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_chaikin_osc(
        self: T,
        fastperiod: int = ...,
        slowperiod: int = ...,
        height: float = ...,
        **kwargs: Any,
    ) -> T: ...
    def add_obv(self: T, height: float = ..., **kwargs: Any) -> T: ...
    def add_clv(self: T, height: float = ..., **kwargs: Any) -> T: ...
    def add_chv(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_roc(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_trix(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_dpo(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_atr(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_volatility(
        self: T, timeperiod: int = ..., height: float = ..., **kwargs: Any
    ) -> T: ...
    def add_patterns(self: T) -> T: ...
    def add_envelope(
        self: T,
        timeperiod: int = ...,
        percentage: float = ...,
        fillcolor: str = ...,
        **kwargs: Any,
    ) -> T: ...

def register_custom_indicator(
    name: str,
    plotter_cls: Any,
    indicator_fn: Any = None,
    **default_kwargs: Any,
) -> None: ...
