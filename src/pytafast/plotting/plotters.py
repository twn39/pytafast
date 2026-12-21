# src/pytafast/plotting/plotters.py
import inspect
import numpy as np
import pandas as pd
import plotly.graph_objects as go


class BasePlotter:
    def __init__(self, indicator_fn, *args, **kwargs):
        self.indicator_fn = indicator_fn
        self.args = args
        self.kwargs = kwargs

    def _require_volume(self, chart):
        if chart.V is None:
            fn_name = getattr(self.indicator_fn, "__name__", "Indicator")
            raise ValueError(
                f"{fn_name} requires a Volume column on the Chart DataFrame"
            )
        return chart.V

    def _map_inputs(self, chart, params=None):
        """Map chart fields (O, H, L, C, V) to the parameters of indicator_fn."""
        if params is None:
            params = list(inspect.signature(self.indicator_fn).parameters.keys())

        if (
            "inOpen" in params
            and "inHigh" in params
            and "inLow" in params
            and "inClose" in params
        ):
            return [chart.O, chart.H, chart.L, chart.C]
        if "inHigh" in params and "inLow" in params and "inClose" in params:
            if "inVolume" in params:
                return [chart.H, chart.L, chart.C, self._require_volume(chart)]
            return [chart.H, chart.L, chart.C]
        if "inHigh" in params and "inLow" in params:
            if "inVolume" in params:
                return [chart.H, chart.L, self._require_volume(chart)]
            return [chart.H, chart.L]
        if "inReal" in params and "inVolume" in params:
            return [chart.C, self._require_volume(chart)]
        if "inReal" in params:
            return [chart.C]
        if "inReal0" in params and "inReal1" in params:
            return [chart.C, self._require_volume(chart)]
        return [chart.C]

    def _get_indicator_kwargs(self, params):
        """Map legacy parameter names (n, sd, f, s, sig, k, d, accel, max_step) to signature names and filter."""
        param_map = {
            "n": "timeperiod",
            "sd": ("nbdevup", "nbdevdn"),
            "f": "fastperiod",
            "s": "slowperiod",
            "sig": "signalperiod",
            "k": "fastk_period",
            "d": "slowd_period",
            "accel": "acceleration",
            "max_step": "maximum",
        }
        mapped_kwargs = {}
        for k, v in self.kwargs.items():
            if k in param_map:
                target = param_map[k]
                if isinstance(target, tuple):
                    for t in target:
                        mapped_kwargs[t] = v
                else:
                    mapped_kwargs[target] = v
            else:
                mapped_kwargs[k] = v

        return {k: v for k, v in mapped_kwargs.items() if k in params}

    def _compute(self, chart):
        """Resolve inputs/kwargs from signature and execute indicator_fn."""
        params = list(inspect.signature(self.indicator_fn).parameters.keys())
        inputs = self._map_inputs(chart, params)
        indicator_kwargs = self._get_indicator_kwargs(params)
        result = self.indicator_fn(*inputs, *self.args, **indicator_kwargs)
        return result, inputs, indicator_kwargs


def _apply_on_valid(arr, fn):
    """Apply a TA-Lib function over non-NaN entries to avoid leading-NaN propagation."""
    valid = ~np.isnan(arr)
    if not np.any(valid):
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


class LinePlotter(BasePlotter):
    """Draws single- or multi-output indicator lines."""

    def plot(self, chart):
        y, _, indicator_kwargs = self._compute(chart)

        if "name" in self.kwargs:
            name = self.kwargs["name"]
        else:
            period = (
                self.args[0] if self.args else indicator_kwargs.get("timeperiod", "")
            )
            name = (
                f"{self.indicator_fn.__name__}({period})"
                if period != ""
                else self.indicator_fn.__name__
            )

        color = self.kwargs.get("color", None)
        width = self.kwargs.get("width", 1.5)
        dash = self.kwargs.get("dash", None)
        subplot = self.kwargs.get("subplot", False)
        height = self.kwargs.get("height", 0.2)
        yrange = self.kwargs.get("yrange", None)
        hlines = self.kwargs.get("hlines", None)

        series_list = (
            [(f"{name}_{i + 1}", part) for i, part in enumerate(y)]
            if isinstance(y, tuple)
            else [(name, y)]
        )

        if subplot:
            traces = [
                go.Scatter(
                    x=chart.dt,
                    y=part,
                    mode="lines",
                    name=label,
                    line={
                        "color": color if i == 0 else None,
                        "width": width,
                        "dash": dash,
                    },
                )
                for i, (label, part) in enumerate(series_list)
            ]
            chart._add_subplot(traces, name, height, yrange, hlines=hlines)
        else:
            for i, (label, part) in enumerate(series_list):
                chart._add_overlay(
                    part,
                    label,
                    color=color if i == 0 else None,
                    width=width,
                    dash=dash,
                )


class BandPlotter(BasePlotter):
    """Draws upper, middle, and lower bands with standard tonexty fill."""

    def plot(self, chart):
        (upper, middle, lower), _, _ = self._compute(chart)

        name = self.kwargs.get("name", self.indicator_fn.__name__)
        fillcolor = self.kwargs.get("fillcolor", "rgba(173, 216, 230, 0.15)")
        linecolor = self.kwargs.get("linecolor", "rgba(173, 216, 230, 0.4)")
        mid_color = self.kwargs.get("mid_color", "rgba(128, 128, 128, 0.5)")

        chart._add_overlay(upper, f"{name} Upper", linecolor, 1)
        chart._add_overlay(lower, f"{name} Lower", linecolor, 1)
        chart.main_traces[-1].fill = "tonexty"
        chart.main_traces[-1].fillcolor = fillcolor
        chart._add_overlay(middle, f"{name} Mid", mid_color, 1, "dash")


class OscillatorPlotter(BasePlotter):
    """Draws an oscillator line in a subplot with native horizontal reference lines."""

    def plot(self, chart):
        y, _, indicator_kwargs = self._compute(chart)

        if "name" in self.kwargs:
            name = self.kwargs["name"]
        else:
            period = (
                self.args[0] if self.args else indicator_kwargs.get("timeperiod", "")
            )
            name = (
                f"{self.indicator_fn.__name__}({period})"
                if period != ""
                else self.indicator_fn.__name__
            )
        color = self.kwargs.get("color", None)
        height = self.kwargs.get("height", 0.2)
        yrange = self.kwargs.get("yrange", None)
        hlines = self.kwargs.get("hlines", [])

        trace = go.Scatter(
            x=chart.dt, y=y, mode="lines", name=name, line={"color": color}
        )
        chart._add_subplot([trace], name, height, yrange, hlines=hlines)


class MACDPlotter(BasePlotter):
    """Draws MACD, signal line, and histogram bars."""

    def plot(self, chart):
        (macd, signal, hist), _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        inc, dec = chart._up_down_colors()

        hist_trace = go.Bar(
            x=chart.dt,
            y=hist,
            name="MACD Hist",
            marker_color=np.where(hist >= 0, inc, dec),
        )
        chart._track_themed_trace(hist_trace, "signed_bars")
        traces = [
            hist_trace,
            go.Scatter(x=chart.dt, y=macd, name="MACD"),
            go.Scatter(x=chart.dt, y=signal, name="MACD Signal"),
        ]
        chart._add_subplot(traces, "MACD", height, hlines=[0])


class StochasticPlotter(BasePlotter):
    """Draws slowk and slowd stochastic lines in a subplot."""

    def plot(self, chart):
        (slowk, slowd), _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        traces = [
            go.Scatter(x=chart.dt, y=slowk, name="%K"),
            go.Scatter(x=chart.dt, y=slowd, name="%D"),
        ]
        chart._add_subplot(traces, "Stoch", height, [0, 100], hlines=[20, 80])


class AroonPlotter(BasePlotter):
    """Draws Aroon Up and Aroon Down lines."""

    def plot(self, chart):
        (aroondown, aroonup), _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        traces = [
            go.Scatter(x=chart.dt, y=aroonup, name="Aroon Up", line={"color": "green"}),
            go.Scatter(
                x=chart.dt, y=aroondown, name="Aroon Down", line={"color": "red"}
            ),
        ]
        chart._add_subplot(traces, "Aroon", height, [0, 100])


class ADXPlotter(BasePlotter):
    """Draws ADX, +DI, and -DI lines."""

    def plot(self, chart):
        import pytafast

        adx, inputs, indicator_kwargs = self._compute(chart)
        n = self.args[0] if self.args else indicator_kwargs.get("timeperiod", 14)

        pdi = pytafast.PLUS_DI(*inputs, *self.args, **indicator_kwargs)
        mdi = pytafast.MINUS_DI(*inputs, *self.args, **indicator_kwargs)

        height = self.kwargs.get("height", 0.2)
        adx_trace = go.Scatter(
            x=chart.dt,
            y=adx,
            name=f"ADX({n})",
            line={"color": chart._default_fg_color()},
        )
        chart._track_themed_trace(adx_trace, "fg_line")
        traces = [
            adx_trace,
            go.Scatter(
                x=chart.dt,
                y=pdi,
                name=f"+DI({n})",
                line={"color": "green", "dash": "dot"},
            ),
            go.Scatter(
                x=chart.dt,
                y=mdi,
                name=f"-DI({n})",
                line={"color": "red", "dash": "dot"},
            ),
        ]
        chart._add_subplot(traces, "ADX", height)


class TDIPlotter(BasePlotter):
    """Draws Traders Dynamic Index (TDI)."""

    def plot(self, chart):
        import pytafast

        n = self.kwargs.get("timeperiod", self.kwargs.get("n", 13))
        rsi_ma1 = self.kwargs.get("rsi_ma1", 2)
        rsi_ma2 = self.kwargs.get("rsi_ma2", 7)
        bb_n = self.kwargs.get("bb_n", 34)
        bb_sd = self.kwargs.get("bb_sd", 1.6185)
        height = self.kwargs.get("height", 0.25)

        rsi = pytafast.RSI(chart.C, n)
        rsi_price_line = _apply_on_valid(rsi, lambda x: pytafast.SMA(x, rsi_ma1))
        trade_signal_line = _apply_on_valid(rsi, lambda x: pytafast.SMA(x, rsi_ma2))
        u, m, lower = _apply_on_valid(
            rsi, lambda x: pytafast.BBANDS(x, bb_n, bb_sd, bb_sd)
        )

        traces = [
            go.Scatter(
                x=chart.dt,
                y=u,
                name="VB Upper",
                line={"color": "rgba(65, 105, 225, 0.35)", "width": 1},
            ),
            go.Scatter(
                x=chart.dt,
                y=lower,
                name="VB Lower",
                line={"color": "rgba(65, 105, 225, 0.35)", "width": 1},
                fill="tonexty",
                fillcolor="rgba(65, 105, 225, 0.08)",
            ),
            go.Scatter(
                x=chart.dt,
                y=m,
                name="Market Base Line",
                line={"color": "orange", "width": 2},
            ),
            go.Scatter(
                x=chart.dt,
                y=rsi_price_line,
                name="RSI Price Line",
                line={"color": "#26a69a", "width": 1.5},
            ),
            go.Scatter(
                x=chart.dt,
                y=trade_signal_line,
                name="Trade Signal",
                line={"color": "#ef5350", "width": 1.5},
            ),
        ]
        chart._add_subplot(traces, "TDI", height, [0, 100], hlines=[32, 50, 68])


class KSTPlotter(BasePlotter):
    """Draws KST and KST Signal lines."""

    def plot(self, chart):
        (k, s), _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        traces = [
            go.Scatter(x=chart.dt, y=k, name="KST"),
            go.Scatter(x=chart.dt, y=s, name="KST Signal"),
        ]
        chart._add_subplot(traces, "KST", height, hlines=[0])


class SMIPlotter(BasePlotter):
    """Draws SMI (Stochastic Momentum Index) and Signal lines."""

    def plot(self, chart):
        (smi, signal), _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        traces = [
            go.Scatter(x=chart.dt, y=smi, name="SMI"),
            go.Scatter(x=chart.dt, y=signal, name="SMI Signal", line={"dash": "dash"}),
        ]
        chart._add_subplot(traces, "SMI", height, [-100, 100], hlines=[-40, 0, 40])


class IchimokuPlotter(BasePlotter):
    """Draws Ichimoku Kinko Hyo (Cloud) on the main chart with shifted future index."""

    def plot(self, chart):
        import pytafast

        if len(chart.dt) == 0:
            return

        n1 = self.kwargs.get("n1", 9)
        n2 = self.kwargs.get("n2", 26)
        n3 = self.kwargs.get("n3", 52)

        t_high = pytafast.MAX(chart.H, n1)
        t_low = pytafast.MIN(chart.L, n1)
        tenkan = (t_high + t_low) / 2.0

        k_high = pytafast.MAX(chart.H, n2)
        k_low = pytafast.MIN(chart.L, n2)
        kijun = (k_high + k_low) / 2.0

        ssa = (tenkan + kijun) / 2.0

        b_high = pytafast.MAX(chart.H, n3)
        b_low = pytafast.MIN(chart.L, n3)
        ssb = (b_high + b_low) / 2.0

        dt_shifted = pd.to_datetime(chart.dt).reset_index(drop=True)
        delta = dt_shifted.diff().median() if len(dt_shifted) > 1 else pd.Timedelta(days=1)
        if pd.isna(delta) or delta <= pd.Timedelta(0):
            delta = pd.Timedelta(days=1)

        last_dt = dt_shifted.iloc[-1]
        is_weekday_daily = (
            delta == pd.Timedelta(days=1)
            and not (dt_shifted.dt.day_of_week >= 5).any()
        )
        if is_weekday_daily:
            future_idx = pd.bdate_range(
                start=last_dt + pd.offsets.BDay(1), periods=n2
            )
            future_dt = pd.Series(future_idx)
        else:
            future_dt = pd.Series([last_dt + (i * delta) for i in range(1, n2 + 1)])

        all_dt = pd.concat([dt_shifted, future_dt], ignore_index=True)

        ssa_padded = np.full(len(all_dt), np.nan)
        ssb_padded = np.full(len(all_dt), np.nan)
        ssa_padded[n2 : n2 + len(ssa)] = ssa
        ssb_padded[n2 : n2 + len(ssb)] = ssb

        chart._add_overlay(tenkan, "Tenkan", "#2962ff", 1.2)
        chart._add_overlay(kijun, "Kijun", "#e53935", 1.2)

        chart.main_traces.append(
            go.Scatter(
                x=all_dt,
                y=ssa_padded,
                name="Senkou Span A",
                line={"color": "rgba(38, 166, 154, 0.7)", "width": 1},
            )
        )
        chart.main_traces.append(
            go.Scatter(
                x=all_dt,
                y=ssb_padded,
                name="Senkou Span B",
                line={"color": "rgba(239, 83, 80, 0.7)", "width": 1},
                fill="tonexty",
                fillcolor="rgba(38, 166, 154, 0.15)",
            )
        )


class ZigZagPlotter(BasePlotter):
    """Draws ZigZag line."""

    def plot(self, chart):
        zz, _, _ = self._compute(chart)
        chart._add_overlay(zz, "ZigZag", "blue", 2, "dashdot")


class SARPlotter(BasePlotter):
    """Draws Parabolic SAR markers."""

    def plot(self, chart):
        s, _, _ = self._compute(chart)
        trace = go.Scatter(
            x=chart.dt,
            y=s,
            mode="markers",
            name="SAR",
            marker={"color": chart._default_fg_color(), "size": 4},
        )
        chart._track_themed_trace(trace, "fg_marker")
        chart.main_traces.append(trace)


class EMVPlotter(BasePlotter):
    """Draws Ease of Movement (EMV) and Signal lines."""

    def plot(self, chart):
        (v, sv), _, indicator_kwargs = self._compute(chart)
        n = self.args[0] if self.args else indicator_kwargs.get("timeperiod", 9)

        height = self.kwargs.get("height", 0.2)
        traces = [
            go.Scatter(x=chart.dt, y=v, name="EMV", line={"width": 1}, opacity=0.5),
            go.Scatter(x=chart.dt, y=sv, name=f"EMV Signal({n})", line={"width": 2}),
        ]
        chart._add_subplot(traces, "EMV", height, hlines=[0])


class CMFPlotter(BasePlotter):
    """Draws Chaikin Money Flow line."""

    def plot(self, chart):
        v, _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.2)
        trace = go.Scatter(x=chart.dt, y=v, name="CMF")
        chart._add_subplot([trace], "CMF", height, hlines=[0])


class OBVPlotter(BasePlotter):
    """Draws On-Balance Volume line with area fill."""

    def plot(self, chart):
        v, _, _ = self._compute(chart)

        height = self.kwargs.get("height", 0.15)
        trace = go.Scatter(x=chart.dt, y=v, name="OBV", fill="tozeroy")
        chart._add_subplot([trace], "OBV", height)


class DPOPlotter(BasePlotter):
    """Draws Detrended Price Oscillator as colored positive/negative bars."""

    def plot(self, chart):
        v, _, indicator_kwargs = self._compute(chart)
        n = self.args[0] if self.args else indicator_kwargs.get("timeperiod", 10)

        height = self.kwargs.get("height", 0.2)
        inc, dec = chart._up_down_colors()
        trace = go.Bar(
            x=chart.dt,
            y=v,
            name=f"DPO({n})",
            marker_color=np.where(v >= 0, inc, dec),
        )
        chart._track_themed_trace(trace, "signed_bars")
        chart._add_subplot([trace], "DPO", height, hlines=[0])


class CLVPlotter(BasePlotter):
    """Draws Close Location Value (CLV) line."""

    def plot(self, chart):
        import pytafast

        v = pytafast.CLV(chart.H, chart.L, chart.C)

        height = self.kwargs.get("height", 0.15)
        trace = go.Scatter(x=chart.dt, y=v, name="CLV")
        chart._add_subplot([trace], "CLV", height, [-1.05, 1.05], hlines=[0])


class VolatilityPlotter(BasePlotter):
    """Draws Chaikin Volatility line."""

    def plot(self, chart):
        import pytafast

        n = (
            self.args[0]
            if self.args
            else self.kwargs.get("timeperiod", self.kwargs.get("n", 10))
        )
        v = pytafast.CHV(chart.H, chart.L, n)

        height = self.kwargs.get("height", 0.2)
        trace = go.Scatter(x=chart.dt, y=v, name=f"ChaikinVol({n})")
        chart._add_subplot([trace], "Chaikin Vol %", height, hlines=[0])


class PatternsPlotter(BasePlotter):
    """Finds and labels all candlestick patterns aggregated by bullish/bearish direction."""

    def plot(self, chart):
        import pytafast

        if len(chart.C) == 0:
            return

        patterns = [m for m in pytafast.__all__ if m.startswith("CDL")]
        bullish: dict[int, list[str]] = {}
        bearish: dict[int, list[str]] = {}

        for p_name in patterns:
            res = getattr(pytafast, p_name)(chart.O, chart.H, chart.L, chart.C)
            short = p_name[3:]
            for idx in np.where(res > 0)[0]:
                bullish.setdefault(int(idx), []).append(short)
            for idx in np.where(res < 0)[0]:
                bearish.setdefault(int(idx), []).append(short)

        span = float(np.nanmax(chart.H) - np.nanmin(chart.L))
        offset = max(span * 0.025, 1e-6)
        inc, dec = chart._up_down_colors()

        if bullish:
            b_idx = sorted(bullish)
            trace = go.Scatter(
                x=chart.dt.iloc[b_idx],
                y=chart.L[b_idx] - offset,
                mode="markers",
                name="Bullish Patterns",
                hovertext=[
                    f"Bullish: {', '.join(bullish[i])}" for i in b_idx
                ],
                hoverinfo="text",
                marker={"symbol": "triangle-up", "size": 8, "color": inc},
            )
            chart._track_themed_trace(trace, "bullish_marker")
            chart.main_traces.append(trace)

        if bearish:
            s_idx = sorted(bearish)
            trace = go.Scatter(
                x=chart.dt.iloc[s_idx],
                y=chart.H[s_idx] + offset,
                mode="markers",
                name="Bearish Patterns",
                hovertext=[
                    f"Bearish: {', '.join(bearish[i])}" for i in s_idx
                ],
                hoverinfo="text",
                marker={"symbol": "triangle-down", "size": 8, "color": dec},
            )
            chart._track_themed_trace(trace, "bearish_marker")
            chart.main_traces.append(trace)


class EnvelopePlotter(BasePlotter):
    """Draws a Moving Average Envelope around SMA."""

    def plot(self, chart):
        import pytafast

        n = (
            self.args[0]
            if len(self.args) > 0
            else self.kwargs.get("timeperiod", self.kwargs.get("n", 20))
        )
        p = (
            self.args[1]
            if len(self.args) > 1
            else self.kwargs.get("percentage", self.kwargs.get("p", 2.5))
        )
        color = self.kwargs.get(
            "fillcolor", self.kwargs.get("color", "rgba(0, 0, 255, 0.1)")
        )

        ma = pytafast.SMA(chart.C, n)
        u = ma * (1 + p / 100.0)
        lower = ma * (1 - p / 100.0)

        chart._add_overlay(u, "Env Upper", "rgba(0, 0, 255, 0.3)", 1, "dot")
        chart._add_overlay(lower, "Env Lower", "rgba(0, 0, 255, 0.3)", 1, "dot")
        chart.main_traces[-1].fill = "tonexty"
        chart.main_traces[-1].fillcolor = color
