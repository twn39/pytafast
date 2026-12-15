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
            self.dt = self.df[resolved_date]
        elif isinstance(self.df.index, pd.DatetimeIndex):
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
        self.title = title
        self.theme = self.THEMES.get(theme, theme)
        self._has_main_price = False

    def _is_dark_theme(self) -> bool:
        return "dark" in self.theme.lower()

    def _default_fg_color(self) -> str:
        return "#e5e7eb" if self._is_dark_theme() else "#1f2937"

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
        is_dark = self._is_dark_theme()
        inc = "#26a69a" if not is_dark else "#00ffad"
        dec = "#ef5350" if not is_dark else "#ff5e5e"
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
        self.main_traces.append(self._make_candlestick_trace(name))
        self._has_main_price = True
        return self

    def add_line(self, name="Close Price", color=None):
        if color is None:
            color = "#1f77b4" if not self._is_dark_theme() else "#e5e7eb"
        self._add_overlay(self.C, name, color, width=2)
        self._has_main_price = True
        return self

    def add_volume(self, height=0.15):
        if self.V is None:
            return self
        is_dark = self._is_dark_theme()
        inc = "#26a69a" if not is_dark else "#00ffad"
        dec = "#ef5350" if not is_dark else "#ff5e5e"
        colors = np.where(self.C >= self.O, inc, dec)
        return self._add_subplot(
            [
                go.Bar(
                    x=self.dt,
                    y=self.V,
                    name="Volume",
                    marker_color=colors,
                    opacity=0.5,
                )
            ],
            "Volume",
            height,
        )

    # --- Generic Indicator Interface ---
    def add_indicator(self, indicator_fn, *args, plotter=None, **kwargs):
        """
        Generic API to compute and add an indicator to the chart.
        If `plotter` is not specified, it will look up the default plotter for the
        indicator in the registry.
        """
        if indicator_fn is not None:
            if isinstance(indicator_fn, str):
                import pytafast

                name = indicator_fn.upper()
                indicator_fn = getattr(pytafast, name)
            else:
                name = indicator_fn.__name__.upper()
        else:
            name = ""

        config = INDICATOR_REGISTRY.get(name, {})
        plotter_cls = plotter or config.get("plotter", LinePlotter)
        merged_kwargs = {**config.get("default_kwargs", {}), **kwargs}

        plotter_instance = plotter_cls(indicator_fn, *args, **merged_kwargs)
        plotter_instance.plot(self)
        return self

    def __getattr__(self, name):
        """Dynamically route chainable add_<indicator> calls to add_indicator."""
        if name.startswith("add_"):
            indicator_name = name[4:].upper()

            import pytafast

            config = INDICATOR_REGISTRY.get(indicator_name, {})

            func = config.get("indicator_fn")
            if func is None:
                func_name = config.get("function", indicator_name)
                func = getattr(pytafast, func_name, None)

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
        if color is None:
            color = self._default_fg_color()
        if not isinstance(x, (list, np.ndarray, pd.Series)):
            x = [x]
        if not isinstance(y, (list, np.ndarray, pd.Series)):
            y = [y]
        self.main_traces.append(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name=name,
                marker={"color": color, "symbol": symbol, "size": size},
            )
        )
        return self

    def add_text(self, x, y, text, color=None, position="top center"):
        if color is None:
            color = self._default_fg_color()
        if not isinstance(x, (list, np.ndarray, pd.Series)):
            x = [x]
        if not isinstance(y, (list, np.ndarray, pd.Series)):
            y = [y]
        if not isinstance(text, (list, np.ndarray, pd.Series)):
            text = [text]
        self.main_traces.append(
            go.Scatter(
                x=x,
                y=y,
                mode="text",
                text=text,
                textposition=position,
                showlegend=False,
                textfont={"color": color},
            )
        )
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
        for i, sp in enumerate(self.subplots):
            row_num = i + 2
            for t in sp["traces"]:
                fig.add_trace(t, row=row_num, col=1)
            fig.update_yaxes(title_text=sp["name"], row=row_num, col=1)
            if sp.get("yrange"):
                fig.update_yaxes(range=sp["yrange"], row=row_num, col=1)
            for hl in sp.get("hlines", []):
                fig.add_hline(
                    y=hl,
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
                    x=s["x"],
                    y=s["y"],
                    text=s["text"],
                    showarrow=True,
                    arrowhead=1,
                    ax=40,
                    ay=0,
                    font={"color": s["color"], "size": 12},
                    bgcolor=annotation_bg,
                    bordercolor=s["color"],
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
                            line={"color": s["color"], "dash": s["dash"]},
                            row=r,
                            col=1,
                        )
            elif s["axis"] == "y":
                fig.add_hline(
                    y=s["y0"],
                    line={"color": s["color"], "dash": s["dash"]},
                    row=1,
                    col=1,
                )

        fig.update_layout(
            title=self.title,
            template=self.theme,
            xaxis_rangeslider_visible=False,
            height=600 + (n_subplots * 150),
            margin={"l": 60, "r": 40, "t": 60, "b": 40},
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
        fig.update_xaxes(rangeslider={"visible": True}, row=1 + n_subplots, col=1)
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
