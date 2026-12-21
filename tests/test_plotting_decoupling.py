# tests/test_plotting_decoupling.py
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from pytafast import Chart
from pytafast.plotting import register_custom_indicator


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 100
    dates = pd.date_range(start="2026-01-01", periods=n, freq="D")
    close = 100 + np.random.randn(n).cumsum()
    open_val = close + np.random.randn(n) * 0.5
    high = np.maximum(open_val, close) + np.random.rand(n)
    low = np.minimum(open_val, close) - np.random.rand(n)
    volume = np.random.randint(1000, 5000, size=n).astype(float)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": open_val,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        }
    )
    return df


def test_core_chart_rendering(sample_data):
    chart = Chart(sample_data)
    # Add standard plots
    chart.add_candlestick()
    chart.add_volume()

    fig = chart.render()
    assert fig is not None
    # We should have main price row and volume row
    # Trace 0 is candlestick
    assert len(fig.data) >= 2
    assert any(isinstance(t, go.Candlestick) for t in fig.data)
    assert any(isinstance(t, go.Bar) for t in fig.data)


def test_dynamic_indicator_routing(sample_data):
    chart = Chart(sample_data)
    # add_sma and add_rsi are handled dynamically via __getattr__
    chart.add_sma(20)
    chart.add_rsi(14)
    chart.add_macd()

    fig = chart.render()
    assert fig is not None

    # Verify traces are added
    # SMA should be in main_traces (overlay)
    assert any(
        t.name and "SMA(20)" in t.name for t in fig.data if isinstance(t, go.Scatter)
    )
    # RSI should be in subplots
    assert any(t.name and "RSI" in t.name for t in fig.data)
    # MACD should be in subplots (MACD line, Signal line, MACD Hist bar)
    assert any(t.name and "MACD" in t.name for t in fig.data)


def test_generic_add_indicator(sample_data):
    chart = Chart(sample_data)

    # Custom indicator function that matches single-input signature
    def my_custom_indicator(inReal, factor=2.0):
        return inReal * factor

    chart.add_indicator(my_custom_indicator, factor=1.5, name="CustomLine")

    fig = chart.render()
    assert fig is not None
    assert any(t.name and "CustomLine" in t.name for t in fig.data)


def test_custom_indicator_registration(sample_data):
    # Custom plotter strategy
    from pytafast.plotting.plotters import BasePlotter

    class SpecialPlotter(BasePlotter):
        def plot(self, chart):
            y = self.indicator_fn(chart.C)
            chart._add_overlay(y, "SpecialOverlay", color="purple", width=3)

    def my_special_indicator(inReal):
        return inReal + 5.0

    # Register the custom indicator with SpecialPlotter and the indicator function
    register_custom_indicator("SPECIAL", SpecialPlotter, my_special_indicator)

    # Plot using dynamic routing
    chart = Chart(sample_data)
    chart.add_special()

    fig = chart.render()
    assert fig is not None
    assert any(t.name and "SpecialOverlay" in t.name for t in fig.data)

    # Find the special trace and check color and width
    special_trace = next(t for t in fig.data if t.name == "SpecialOverlay")
    assert special_trace.line.color == "purple"
    assert special_trace.line.width == 3


def test_nonexistent_indicator_raises_attribute_error(sample_data):
    chart = Chart(sample_data)
    with pytest.raises(AttributeError):
        chart.add_nonexistent_indicator_12345()


def test_evwma_clv_and_volatility_plotters(sample_data):
    import pytafast

    chart = Chart(sample_data)
    chart.add_evwma(n=20).add_clv().add_volatility(n=10)

    fig = chart.render()
    assert fig is not None
    assert any(t.name and "EVWMA" in t.name for t in fig.data)

    clv_trace = next(t for t in fig.data if t.name == "CLV")
    expected_clv = pytafast.CLV(chart.H, chart.L, chart.C)
    np.testing.assert_allclose(clv_trace.y, expected_clv, equal_nan=True)

    vol_trace = next(t for t in fig.data if t.name == "ChaikinVol(10)")
    expected_chv = pytafast.CHV(chart.H, chart.L, 10)
    np.testing.assert_allclose(vol_trace.y, expected_chv, equal_nan=True)


def test_datetime_index_and_lowercase_columns(sample_data):
    df = sample_data.set_index("Date").rename(columns=str.lower)
    chart = Chart(df, title="Lowercase Test", theme="dark")
    fig = chart.add_sma(n=20).add_adx().add_sar().add_last().render()

    assert fig.layout.title.text == "Lowercase Test"
    assert (
        fig.layout.template == go.Figure(layout_template="plotly_dark").layout.template
    )
    # Default candlestick should be prepended before overlays without mutating chart
    assert isinstance(fig.data[0], go.Candlestick)
    assert not chart._has_main_price
    assert not any(isinstance(t, go.Candlestick) for t in chart.main_traces)
    # Keyword argument period reflected in legend name
    assert any(t.name == "SMA(20)" for t in fig.data)
    # Dark-theme aware ADX and SAR foreground colors
    adx_trace = next(t for t in fig.data if t.name == "ADX(14)")
    sar_trace = next(t for t in fig.data if t.name == "SAR")
    assert adx_trace.line.color == "#e5e7eb"
    assert sar_trace.marker.color == "#e5e7eb"
    assert fig.layout.annotations[0].bgcolor == "#1e1e1e"


def test_missing_volume_raises_clear_error(sample_data):
    df = sample_data.drop(columns=["Volume"])
    chart = Chart(df)
    with pytest.raises(ValueError, match="Volume"):
        chart.add_obv()
    with pytest.raises(ValueError, match="Volume"):
        chart.add_evwma()


def test_native_hlines_and_stub_aligned_kwargs(sample_data):
    chart = (
        Chart(sample_data)
        .set_title("Native Hlines")
        .hide_gaps(weekends=True, holidays=["2026-01-01"])
        .add_rsi(timeperiod=14)
        .add_roc(timeperiod=10)
        .add_chv(timeperiod=12)
        .add_envelope(timeperiod=15, percentage=3.0, fillcolor="rgba(255,0,0,0.1)")
    )
    fig = chart.render()

    assert fig.layout.title.text == "Native Hlines"
    # RSI (2 hlines) + ROC (1 hline) rendered as layout shapes, not dummy scatter traces
    hline_ys = [s.y0 for s in fig.layout.shapes if s.type == "line"]
    assert 30 in hline_ys and 70 in hline_ys and 0 in hline_ys
    assert sum(1 for t in fig.data if t.name is None) == 0

    # CHV alias & stub-aligned kwargs honored
    assert any(t.name == "ChaikinVol(12)" for t in fig.data)
    env_lower = next(t for t in fig.data if t.name == "Env Lower")
    assert env_lower.fillcolor == "rgba(255,0,0,0.1)"

    # Plotly requires `values` rangebreak before `bounds`
    rbs = fig.layout.xaxis.rangebreaks
    assert len(rbs) == 2
    assert list(rbs[0].values) == ["2026-01-01"]
    assert list(rbs[1].bounds) == ["sat", "mon"]


def test_unsorted_dataframe_auto_sorted(sample_data):
    expected_chart = Chart(sample_data).add_candlestick().add_sma(n=10).add_last()
    expected_fig = expected_chart.render()

    rev_df = sample_data.iloc[::-1].reset_index(drop=True)
    rev_chart = Chart(rev_df).add_candlestick().add_sma(n=10).add_last()
    rev_fig = rev_chart.render()

    np.testing.assert_array_equal(rev_chart.C, expected_chart.C)
    exp_sma = next(t for t in expected_fig.data if t.name == "SMA(10)")
    rev_sma = next(t for t in rev_fig.data if t.name == "SMA(10)")
    np.testing.assert_allclose(rev_sma.y, exp_sma.y, equal_nan=True)
    assert rev_fig.layout.annotations[0].text == expected_fig.layout.annotations[0].text

    rev_idx_df = sample_data.set_index("Date").iloc[::-1]
    rev_idx_chart = Chart(rev_idx_df)
    np.testing.assert_array_equal(rev_idx_chart.C, expected_chart.C)


def test_set_theme_after_add_updates_default_colors(sample_data):
    chart = (
        Chart(sample_data)
        .add_candlestick()
        .add_line(name="DefaultClose")
        .add_line(name="CustomClose", color="orange")
        .add_volume()
        .add_points(sample_data["Date"].iloc[0], sample_data["Close"].iloc[0])
        .add_text(sample_data["Date"].iloc[0], sample_data["Close"].iloc[0], "Hi")
        .add_adx()
        .add_sar()
        .set_theme("dark")
    )
    fig = chart.render()

    candle = next(t for t in fig.data if isinstance(t, go.Candlestick))
    assert candle.increasing.line.color == "#00ffad"
    assert candle.decreasing.line.color == "#ff5e5e"

    default_line = next(t for t in fig.data if t.name == "DefaultClose")
    custom_line = next(t for t in fig.data if t.name == "CustomClose")
    assert default_line.line.color == "#e5e7eb"
    assert custom_line.line.color == "orange"

    vol = next(t for t in fig.data if isinstance(t, go.Bar))
    assert set(vol.marker.color).issubset({"#00ffad", "#ff5e5e"})

    adx_trace = next(t for t in fig.data if t.name == "ADX(14)")
    sar_trace = next(t for t in fig.data if t.name == "SAR")
    pts_trace = next(t for t in fig.data if t.name == "Points")
    txt_trace = next(
        t for t in fig.data if isinstance(t, go.Scatter) and t.mode == "text"
    )
    assert adx_trace.line.color == "#e5e7eb"
    assert sar_trace.marker.color == "#e5e7eb"
    assert pts_trace.marker.color == "#e5e7eb"
    assert txt_trace.textfont.color == "#e5e7eb"


def test_rangeslider_and_add_last_boundaries(sample_data):
    single_fig = Chart(sample_data).add_candlestick().add_last().render()
    assert single_fig.layout.xaxis.rangeslider.visible is True
    assert single_fig.layout.xaxis.rangeslider.thickness == pytest.approx(0.08)
    ann = single_fig.layout.annotations[0]
    assert ann.xref == "x domain"
    assert ann.x == 1.0
    assert ann.xanchor == "right"
    assert single_fig.layout.legend.traceorder == "normal"

    multi_fig = Chart(sample_data).add_candlestick().add_volume().render()
    assert not multi_fig.layout.xaxis.rangeslider.visible
    assert not multi_fig.layout.xaxis2.rangeslider.visible

    empty_df = sample_data.iloc[0:0]
    empty_fig = Chart(empty_df).add_candlestick().add_volume().add_last().render()
    assert len(empty_fig.layout.annotations) == 0


def test_all_registered_indicators_render_with_valid_data(sample_data):
    from pytafast.plotting.registry import INDICATOR_REGISTRY

    for key in INDICATOR_REGISTRY:
        chart = Chart(sample_data)
        getattr(chart, f"add_{key.lower()}")()
        fig = chart.render()
        ind_traces = fig.data[1:]
        assert len(ind_traces) > 0, f"{key} produced no traces"
        has_valid = any(
            np.any(~np.isnan(np.asarray(t.y, dtype=float)))
            for t in ind_traces
            if getattr(t, "y", None) is not None
        )
        assert has_valid, f"{key} produced all-NaN traces"


def test_ichimoku_business_day_future_dates_and_patterns_aggregation():
    np.random.seed(7)
    n = 120
    dates = pd.bdate_range(start="2025-09-01", periods=n)
    close = 100 + np.random.randn(n).cumsum()
    open_val = close + np.random.randn(n) * 0.6
    high = np.maximum(open_val, close) + np.random.rand(n)
    low = np.minimum(open_val, close) - np.random.rand(n)
    df = pd.DataFrame(
        {"Date": dates, "Open": open_val, "High": high, "Low": low, "Close": close}
    )

    fig_ichi = Chart(df).add_ichimoku().hide_gaps().render()
    ssa = next(t for t in fig_ichi.data if t.name == "Senkou Span A")
    future_dts = pd.to_datetime(ssa.x[n:])
    assert len(future_dts) == 26
    assert not (future_dts.day_of_week >= 5).any()

    fig_pat = Chart(df).add_patterns().set_theme("dark").render()
    pat_traces = [
        t for t in fig_pat.data if t.name in ("Bullish Patterns", "Bearish Patterns")
    ]
    assert len(pat_traces) <= 2
    for t in pat_traces:
        if t.name == "Bullish Patterns":
            assert t.marker.symbol == "triangle-up"
            assert t.marker.color == "#00ffad"
        else:
            assert t.marker.symbol == "triangle-down"
            assert t.marker.color == "#ff5e5e"


def test_multi_output_fallback_and_signed_bar_themes(sample_data):
    fig_multi = Chart(sample_data).add_mama().add_gmma().render()
    mama_traces = [t for t in fig_multi.data if t.name and t.name.startswith("MAMA_")]
    gmma_traces = [t for t in fig_multi.data if t.name and t.name.startswith("GMMA_")]
    assert len(mama_traces) == 2
    assert len(gmma_traces) == 12
    for t in mama_traces:
        assert np.asarray(t.y, dtype=float).ndim == 1

    fig_dark = Chart(sample_data).add_macd().add_dpo().set_theme("dark").render()
    macd_hist = next(t for t in fig_dark.data if t.name == "MACD Hist")
    dpo_bar = next(t for t in fig_dark.data if t.name == "DPO(10)")
    assert set(macd_hist.marker.color).issubset({"#00ffad", "#ff5e5e"})
    assert set(dpo_bar.marker.color).issubset({"#00ffad", "#ff5e5e"})


def test_shapes_explicit_line_width_across_all_themes(sample_data):
    for theme in Chart.THEMES:
        fig = (
            Chart(sample_data)
            .add_candlestick()
            .add_rsi(14)
            .add_hline(100.0)
            .add_vline(sample_data["Date"].iloc[20])
            .add_last()
            .set_theme(theme)
            .render()
        )
        line_shapes = [s for s in fig.layout.shapes if s.type == "line"]
        assert len(line_shapes) >= 5
        for s in line_shapes:
            assert s.line.width > 0, f"Theme {theme} produced 0-width line shape"
            assert s.opacity == 1.0


def test_add_indicator_string_resolves_registry_and_custom(sample_data):
    from pytafast.plotting.plotters import LinePlotter

    for name in ("keltner", "donchian", "ICHIMOKU", "TDI", "PATTERNS", "ENVELOPE"):
        fig = Chart(sample_data).add_indicator(name).render()
        assert len(fig.data) > 1, (
            f"add_indicator({name!r}) produced no indicator traces"
        )

    def custom_mid(inHigh, inLow):
        return (inHigh + inLow) / 2.0

    register_custom_indicator("CUSTOM_STR_IND", LinePlotter, custom_mid, color="teal")
    fig_custom = Chart(sample_data).add_indicator("CUSTOM_STR_IND").render()
    assert any(
        t.line.color == "teal" for t in fig_custom.data if isinstance(t, go.Scatter)
    )

    with pytest.raises(AttributeError):
        Chart(sample_data).add_indicator("NONEXISTENT_INDICATOR_999")


def test_add_points_and_text_accept_tuple_and_index(sample_data):
    dates_tuple = (sample_data["Date"].iloc[5], sample_data["Date"].iloc[10])
    prices_tuple = (
        float(sample_data["Close"].iloc[5]),
        float(sample_data["Close"].iloc[10]),
    )
    idx_dates = pd.DatetimeIndex(dates_tuple)

    chart = (
        Chart(sample_data)
        .add_points(dates_tuple, prices_tuple, name="TuplePts")
        .add_text(idx_dates, prices_tuple, ("A", "B"))
    )
    fig = chart.render()
    pts = next(t for t in fig.data if t.name == "TuplePts")
    txt = next(t for t in fig.data if isinstance(t, go.Scatter) and t.mode == "text")
    assert len(pts.x) == 2
    assert len(pts.y) == 2
    assert len(txt.x) == 2
    assert list(txt.text) == ["A", "B"]


def test_flat_zero_volume_emv_cmf_no_runtime_warning():
    import warnings

    n = 40
    df_flat = pd.DataFrame(
        {
            "Date": pd.bdate_range("2026-01-01", periods=n),
            "Open": np.full(n, 50.0),
            "High": np.full(n, 50.0),
            "Low": np.full(n, 50.0),
            "Close": np.full(n, 50.0),
            "Volume": np.zeros(n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig = Chart(df_flat).add_bbands().add_emv().add_cmf().add_last().render()
    assert fig.layout.legend.traceorder == "normal"
