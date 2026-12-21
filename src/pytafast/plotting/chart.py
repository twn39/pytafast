# src/pytafast/plotting/chart.py
import importlib.util
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plotters import LinePlotter
from .registry import INDICATOR_REGISTRY


def _resolve_column(df, name):
    if name in df.columns:
        return name
    target = name.lower()
    for col in df.columns:
        if isinstance(col, str) and col.lower() == target:
            return col
    return None


class Chart:
    """
    A quantmod-inspired chaining chart builder for pytafast using Plotly.
    """

    THEMES = {
        "light": "plotly_white",
        "dark": "plotly_dark",
        "ggplot2": "ggplot2",
        "seaborn": "seaborn",
        "simple": "simple_white",
    }

    def __init__(
        self,
        df,
        date_col="Date",
        open_col="Open",
        high_col="High",
        low_col="Low",
        close_col="Close",
        vol_col="Volume",
        title="pytafast Analysis",
        theme="light",
    ):
        self.df = df.copy()

        resolved_date = _resolve_column(self.df, date_col)
        if resolved_date is not None:
            if not pd.api.types.is_datetime64_any_dtype(self.df[resolved_date]):
                self.df[resolved_date] = pd.to_datetime(self.df[resolved_date])
            if not self.df[resolved_date].is_monotonic_increasing:
                self.df = self.df.sort_values(resolved_date, kind="mergesort")
            self.dt = self.df[resolved_date]
        elif isinstance(self.df.index, pd.DatetimeIndex):
            if not self.df.index.is_monotonic_increasing:
                self.df = self.df.sort_index(kind="mergesort")
            self.dt = pd.Series(self.df.index, index=self.df.index)
        else:
            raise KeyError(
                f"Date column {date_col!r} not found and DataFrame index is not a DatetimeIndex"
            )

        def _extract(col_name, required=True):
            resolved = _resolve_column(self.df, col_name)
            if resolved is None:
                if required:
                    raise KeyError(col_name)
                return None
            return np.ascontiguousarray(self.df[resolved].to_numpy(), dtype=np.float64)

        self.O = _extract(open_col)
        self.H = _extract(high_col)
        self.L = _extract(low_col)
        self.C = _extract(close_col)
        self.V = _extract(vol_col, required=False)

        self.main_traces = []
        self.subplots = []
        self.shapes = []
        self._rangebreaks = []
        self._themed_traces = {}
        self.title = title
        self.theme = self.THEMES.get(theme, theme)
        self._has_main_price = False

    def _is_dark_theme(self) -> bool:
        return "dark" in self.theme.lower()

    def _default_fg_color(self) -> str:
        return "#e5e7eb" if self._is_dark_theme() else "#1f2937"

    def _up_down_colors(self) -> tuple[str, str]:
        if self._is_dark_theme():
            return "#00ffad", "#ff5e5e"
        return "#26a69a", "#ef5350"

    def _default_line_color(self) -> str:
        return "#e5e7eb" if self._is_dark_theme() else "#1f77b4"

    def _track_themed_trace(self, trace, role: str):
        self._themed_traces[id(trace)] = role
        return trace

    def _apply_trace_theme(self, trace, role: str):
        if role == "candlestick":
            inc, dec = self._up_down_colors()
            trace.update(
                increasing_line_color=inc,
                decreasing_line_color=dec,
                increasing_fillcolor=inc,
                decreasing_fillcolor=dec,
            )
        elif role == "volume":
            inc, dec = self._up_down_colors()
            trace.update(marker_color=np.where(self.C >= self.O, inc, dec))
        elif role == "signed_bars":
            inc, dec = self._up_down_colors()
            y_arr = np.asarray(trace.y, dtype=np.float64)
            trace.update(marker_color=np.where(y_arr >= 0, inc, dec))
        elif role == "bullish_marker":
            inc, _ = self._up_down_colors()
            trace.update(marker={"color": inc})
        elif role == "bearish_marker":
            _, dec = self._up_down_colors()
            trace.update(marker={"color": dec})
        elif role == "close_line":
            trace.update(line={"color": self._default_line_color()})
        elif role == "fg_line":
            trace.update(line={"color": self._default_fg_color()})
        elif role == "fg_marker":
            trace.update(marker={"color": self._default_fg_color()})
        elif role == "fg_text":
            trace.update(textfont={"color": self._default_fg_color()})

    def set_title(self, title):
        """Set the chart title."""
        self.title = title
        return self

    def set_theme(self, theme_name):
        """Set the chart theme (light, dark, ggplot2, seaborn, simple, or a Plotly template)."""
        self.theme = self.THEMES.get(theme_name, theme_name)
        return self

    def hide_gaps(self, weekends=True, holidays=None, rangebreaks=None):
        """Hide non-trading time gaps via O(1) Plotly rangebreaks."""
        breaks = []
        # Plotly requires explicit `values` breaks before pattern/bounds breaks
        if holidays is not None:
            breaks.append({"values": list(holidays)})
        if weekends:
            breaks.append({"bounds": ["sat", "mon"]})
        if rangebreaks is not None:
            breaks.extend(rangebreaks)
        self._rangebreaks = breaks
        return self

    # --- Internal Helpers ---
    def _add_overlay(self, y, name, color=None, width=1.5, dash=None):
        trace = go.Scatter(
            x=self.dt,
            y=y,
            mode="lines",
            name=name,
            line={"color": color, "width": width, "dash": dash},
        )
        self.main_traces.append(trace)
        return self

    def _add_subplot(self, traces, name, height=0.2, yrange=None, hlines=None):
        self.subplots.append(
            {
                "traces": traces,
                "height": height,
                "name": name,
                "yrange": yrange,
                "hlines": list(hlines) if hlines else [],
            }
        )
        return self

    def _make_candlestick_trace(self, name="Price"):
        inc, dec = self._up_down_colors()
        return go.Candlestick(
            x=self.dt,
            open=self.O,
            high=self.H,
            low=self.L,
            close=self.C,
            name=name,
            increasing_line_color=inc,
            decreasing_line_color=dec,
            increasing_fillcolor=inc,
            decreasing_fillcolor=dec,
        )

    # --- Core Plots ---
    def add_candlestick(self, name="Price"):
        trace = self._make_candlestick_trace(name)
        self._track_themed_trace(trace, "candlestick")
        self.main_traces.append(trace)
        self._has_main_price = True
        return self

    def add_line(self, name="Close Price", color=None):
        is_default = color is None
        if is_default:
            color = self._default_line_color()
        self._add_overlay(self.C, name, color, width=2)
        if is_default:
            self._track_themed_trace(self.main_traces[-1], "close_line")
        self._has_main_price = True
        return self

    def add_volume(self, height=0.15):
        if self.V is None:
            return self
        inc, dec = self._up_down_colors()
        colors = np.where(self.C >= self.O, inc, dec)
        trace = go.Bar(
            x=self.dt,
            y=self.V,
            name="Volume",
            marker_color=colors,
            opacity=0.5,
        )
        self._track_themed_trace(trace, "volume")
        return self._add_subplot([trace], "Volume", height)

    # --- Generic Indicator Interface ---
    @staticmethod
    def _resolve_indicator_name(indicator_name: str):
        import pytafast

        key = indicator_name.upper()
        config = INDICATOR_REGISTRY.get(key, {})
        func = config.get("indicator_fn")
        if func is None:
            func_name = config.get("function", key)
            func = getattr(pytafast, func_name, None)
        return key, config, func

    def add_indicator(self, indicator_fn, *args, plotter=None, **kwargs):
        """
        Generic API to compute and add an indicator to the chart.
        If `plotter` is not specified, it will look up the default plotter for the
        indicator in the registry.
        """
        if indicator_fn is not None:
            if isinstance(indicator_fn, str):
                name, config, resolved_fn = self._resolve_indicator_name(indicator_fn)
                if name not in INDICATOR_REGISTRY and resolved_fn is None:
                    raise AttributeError(
                        f"module 'pytafast' has no indicator {indicator_fn!r}"
                    )
                indicator_fn = resolved_fn
            else:
                name = indicator_fn.__name__.upper()
                config = INDICATOR_REGISTRY.get(name, {})
        else:
            name = ""
            config = {}

        plotter_cls = plotter or config.get("plotter", LinePlotter)
        merged_kwargs = {**config.get("default_kwargs", {}), **kwargs}

        plotter_instance = plotter_cls(indicator_fn, *args, **merged_kwargs)
        plotter_instance.plot(self)
        return self

    def __getattr__(self, name):
        """Dynamically route chainable add_<indicator> calls to add_indicator."""
        if name.startswith("add_"):
            indicator_name, config, func = self._resolve_indicator_name(name[4:])

            if indicator_name in INDICATOR_REGISTRY or func is not None:
                plotter_cls = config.get("plotter", LinePlotter)
                default_kwargs = config.get("default_kwargs", {})

                def wrapper(*args, **kwargs):
                    merged = {**default_kwargs, **kwargs}
                    return self.add_indicator(
                        func, *args, plotter=plotter_cls, **merged
                    )

                return wrapper

        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    # --- Shapes and Annotation Overlays ---
    def add_shading(self, start, end, color="rgba(128, 128, 128, 0.2)"):
        self.shapes.append(
            {"type": "rect", "x0": start, "x1": end, "color": color, "axis": "x"}
        )
        return self

    def add_hline(self, y, color="gray", dash="dash"):
        self.shapes.append(
            {
                "type": "line",
                "y0": y,
                "y1": y,
                "color": color,
                "dash": dash,
                "axis": "y",
            }
        )
        return self

    def add_vline(self, x, color="gray", dash="dash"):
        self.shapes.append(
            {
                "type": "line",
                "x0": x,
                "x1": x,
                "color": color,
                "dash": dash,
                "axis": "x",
            }
        )
        return self

    def add_last(self, color="red"):
        if len(self.C) == 0:
            return self
        last_price = self.C[-1]
        self.add_hline(last_price, color=color, dash="dash")
        self.shapes.append(
            {
                "type": "text",
                "x": self.dt.iloc[-1],
                "y": last_price,
                "text": f"{last_price:.2f}",
                "color": color,
            }
        )
        return self

    def add_points(self, x, y, name="Points", color=None, symbol="circle", size=8):
        is_default = color is None
        if is_default:
            color = self._default_fg_color()
        seq_types = (list, tuple, np.ndarray, pd.Series, pd.Index)
        if not isinstance(x, seq_types):
            x = [x]
        if not isinstance(y, seq_types):
            y = [y]
        trace = go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name=name,
            marker={"color": color, "symbol": symbol, "size": size},
        )
        if is_default:
            self._track_themed_trace(trace, "fg_marker")
        self.main_traces.append(trace)
        return self

    def add_text(self, x, y, text, color=None, position="top center"):
        is_default = color is None
        if is_default:
            color = self._default_fg_color()
        seq_types = (list, tuple, np.ndarray, pd.Series, pd.Index)
        if not isinstance(x, seq_types):
            x = [x]
        if not isinstance(y, seq_types):
            y = [y]
        if not isinstance(text, seq_types):
            text = [text]
        trace = go.Scatter(
            x=x,
            y=y,
            mode="text",
            text=text,
            textposition=position,
            showlegend=False,
            textfont={"color": color},
        )
        if is_default:
            self._track_themed_trace(trace, "fg_text")
        self.main_traces.append(trace)
        return self

    # --- Render Engine ---
    def render(self):
        main_traces = list(self.main_traces)
        if not self._has_main_price:
            main_traces.insert(0, self._make_candlestick_trace())

        n_subplots = len(self.subplots)
        sub_heights = [sp["height"] for sp in self.subplots]

        total_sub_weight = sum(sub_heights)
        main_weight = max(0.4, 1.0 - total_sub_weight - (0.02 * n_subplots))

        total_weight = main_weight + total_sub_weight
        row_heights = [main_weight / total_weight] + [
            h / total_weight for h in sub_heights
        ]

        fig = make_subplots(
            rows=1 + n_subplots,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=row_heights,
        )

        fig.update_yaxes(title_text="Price", row=1, col=1)

        for t in main_traces:
            fig.add_trace(t, row=1, col=1)
            role = self._themed_traces.get(id(t))
            if role is not None:
                self._apply_trace_theme(fig.data[-1], role)
        for i, sp in enumerate(self.subplots):
            row_num = i + 2
            for t in sp["traces"]:
                fig.add_trace(t, row=row_num, col=1)
                role = self._themed_traces.get(id(t))
                if role is not None:
                    self._apply_trace_theme(fig.data[-1], role)
            fig.update_yaxes(title_text=sp["name"], row=row_num, col=1)
            if sp.get("yrange"):
                fig.update_yaxes(range=sp["yrange"], row=row_num, col=1)
            for hl in sp.get("hlines", []):
                fig.add_hline(
                    y=hl,
                    opacity=1.0,
                    line={
                        "color": "rgba(128, 128, 128, 0.5)",
                        "dash": "dash",
                        "width": 1,
                    },
                    row=row_num,
                    col=1,
                )

        annotation_bg = "#1e1e1e" if self._is_dark_theme() else "white"
        for s in self.shapes:
            if s.get("type") == "text":
                fig.add_annotation(
                    xref="x domain",
                    x=1.0,
                    xanchor="right",
                    xshift=-4,
                    y=s["y"],
                    yanchor="bottom",
                    yshift=2,
                    text=s["text"],
                    showarrow=False,
                    font={"color": s["color"], "size": 12},
                    bgcolor=annotation_bg,
                    bordercolor=s["color"],
                    borderpad=3,
                    row=1,
                    col=1,
                )
                continue

            if s["axis"] == "x":
                if s["type"] == "rect":
                    fig.add_vrect(
                        x0=s["x0"],
                        x1=s["x1"],
                        fillcolor=s["color"],
                        opacity=1.0,
                        layer="below",
                        line_width=0,
                        row=1,
                        col=1,
                    )
                else:
                    for r in range(1, 2 + n_subplots):
                        fig.add_vline(
                            x=s["x0"],
                            opacity=1.0,
                            line={"color": s["color"], "dash": s["dash"], "width": 1.5},
                            row=r,
                            col=1,
                        )
            elif s["axis"] == "y":
                fig.add_hline(
                    y=s["y0"],
                    opacity=1.0,
                    line={"color": s["color"], "dash": s["dash"], "width": 1.5},
                    row=1,
                    col=1,
                )

        fig.update_layout(
            title=self.title,
            template=self.theme,
            xaxis_rangeslider_visible=False,
            height=600 + (n_subplots * 150),
            margin={"l": 60, "r": 40, "t": 60, "b": 40},
            legend={"traceorder": "normal"},
            hovermode="x unified",
            hoversubplots="axis",
        )
        fig.update_xaxes(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikedash="dash",
            spikecolor="rgba(128, 128, 128, 0.5)",
        )
        fig.update_yaxes(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikedash="dash",
            spikecolor="rgba(128, 128, 128, 0.5)",
        )
        if self._rangebreaks:
            fig.update_xaxes(rangebreaks=self._rangebreaks)
        if n_subplots == 0:
            fig.update_xaxes(
                rangeslider={"visible": True, "thickness": 0.08}, row=1, col=1
            )
        return fig

    def show(self):
        self.render().show()

    def save_html(self, filename="chart.html"):
        self.render().write_html(filename)

    def save_image(self, filename="chart.png", w=1200, h=800):
        if importlib.util.find_spec("kaleido") is None:
            raise ImportError(
                "The 'kaleido' package is required for saving images. "
                "Install it with 'pip install kaleido'."
            )

        import warnings

        f = self.render()
        f.update_layout(width=w, height=h)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
            )
            f.write_image(filename)
        print(f"Chart image saved to {filename}")
