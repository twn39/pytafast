import pytest
import numpy as np
import pytafast
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILES = (
    [
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.endswith(".csv")
        and "r_all_results" not in f
        and "expected" not in f
        and "benchmark" not in f
    ]
    if os.path.exists(DATA_DIR)
    else []
)


def assert_aligned(p_val, r_val, indicator_name="Unknown", rtol=1e-5, atol=1e-5):
    """Compare Python and R results only where both are not NaN."""
    mask = (~np.isnan(p_val)) & (~np.isnan(r_val))
    if not np.any(mask):
        assert False, f"[{indicator_name}] No overlapping non-NaN values to compare"
    np.testing.assert_allclose(
        p_val[mask],
        r_val[mask],
        rtol=rtol,
        atol=atol,
        err_msg=f"Mismatch in {indicator_name}",
    )


# --- 1. Overlap Studies ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_overlap_alignment(reference_data):
    df, r_df = reference_data
    H, L, C = df["High"].values, df["Low"].values, df["Close"].values

    # Simple, Exponential, Weighted MA
    assert_aligned(pytafast.SMA(C, 30), r_df["SMA"].values, "SMA")
    assert_aligned(pytafast.EMA(C, 30), r_df["EMA"].values, "EMA")
    assert_aligned(pytafast.WMA(C, 30), r_df["WMA"].values, "WMA")

    # Removed SAR to Known Mismatches

    # Bollinger Bands
    u, m, l = pytafast.BBANDS(C, 5, 2.0, 2.0, matype=0)
    assert_aligned(u, r_df["BBANDS_0"].values, "BBANDS_UP")
    assert_aligned(m, r_df["BBANDS_1"].values, "BBANDS_MID")
    assert_aligned(l, r_df["BBANDS_2"].values, "BBANDS_DN")


# --- 2. Momentum Indicators ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_momentum_alignment(reference_data):
    df, r_df = reference_data
    H, L, C, V = (
        df["High"].values,
        df["Low"].values,
        df["Close"].values,
        df["Volume"].values,
    )

    # RSI (Wilder smoothed internally by TTR)
    assert_aligned(pytafast.RSI(C, 14), r_df["RSI"].values, "RSI")

    # Removed MACD to Known Mismatches

    # Momentum & Rate of Change
    assert_aligned(pytafast.MOM(C, 10), r_df["MOM"].values, "MOM")
    assert_aligned(pytafast.ROC(C, 10), r_df["ROC"].values, "ROC")
    assert_aligned(pytafast.ROCP(C, 10), r_df["ROCP"].values, "ROCP")
    assert_aligned(pytafast.ROCR(C, 10), r_df["ROCR"].values, "ROCR")
    assert_aligned(pytafast.ROCR100(C, 10), r_df["ROCR100"].values, "ROCR100")

    # Commodity Channel Index
    assert_aligned(pytafast.CCI(H, L, C, 14), r_df["CCI"].values, "CCI")

    # Money Flow Index
    assert_aligned(pytafast.MFI(H, L, C, V, 14), r_df["MFI"].values, "MFI")

    # Williams %R (TTR WPR with scale=TRUE matches TA-Lib [-100, 0] range)
    assert_aligned(pytafast.WILLR(H, L, C, 14), r_df["WILLR"].values, "WILLR")

    # Aroon
    dn, up = pytafast.AROON(H, L, 14)
    assert_aligned(dn, r_df["AROON_0"].values, "AROON_DN")
    assert_aligned(up, r_df["AROON_1"].values, "AROON_UP")
    assert_aligned(pytafast.AROONOSC(H, L, 14), r_df["AROONOSC"].values, "AROONOSC")


# --- 3. Volatility & Volume ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_volatility_volume_alignment(reference_data):
    df, r_df = reference_data
    H, L, C, V = (
        df["High"].values,
        df["Low"].values,
        df["Close"].values,
        df["Volume"].values,
    )

    # ATR, TR & Population STDDEV (technical analysis standard, divisor N)
    assert_aligned(pytafast.ATR(H, L, C, 14), r_df["ATR"].values, "ATR")
    assert_aligned(pytafast.TRANGE(H, L, C), r_df["TRANGE"].values, "TRANGE")
    assert_aligned(pytafast.STDDEV(C, 5), r_df["STDDEV"].values, "STDDEV")

    # On Balance Volume & Accumulation/Distribution
    assert_aligned(pytafast.OBV(C, V), r_df["OBV"].values, "OBV")
    assert_aligned(pytafast.AD(H, L, C, V), r_df["AD"].values, "AD")


# --- 4. Price & Math ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_price_math_alignment(reference_data):
    df, r_df = reference_data
    O, H, L, C = (
        df["Open"].values,
        df["High"].values,
        df["Low"].values,
        df["Close"].values,
    )

    assert_aligned(pytafast.TYPPRICE(H, L, C), r_df["TYPPRICE"].values)
    assert_aligned(pytafast.WCLPRICE(H, L, C), r_df["WCLPRICE"].values)
    assert_aligned(pytafast.MEDPRICE(H, L), r_df["MEDPRICE"].values)
    assert_aligned(pytafast.AVGPRICE(O, H, L, C), r_df["AVGPRICE"].values)

    assert_aligned(pytafast.ADD(H, L), r_df["ADD"].values)
    assert_aligned(pytafast.SUB(H, L), r_df["SUB"].values)
    assert_aligned(pytafast.MULT(H, L), r_df["MULT"].values)
    assert_aligned(pytafast.DIV(H, L), r_df["DIV"].values)

    assert_aligned(pytafast.SQRT(C), r_df["SQRT"].values)
    assert_aligned(pytafast.LN(C), r_df["LN"].values)
    assert_aligned(pytafast.LOG10(C), r_df["LOG10"].values)
    assert_aligned(pytafast.SIN(C), r_df["SIN"].values)
    assert_aligned(pytafast.COS(C), r_df["COS"].values)
    assert_aligned(pytafast.TAN(C), r_df["TAN"].values)


# --- 5. Custom / R-consistent Indicators ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_emv_dpo_clv_alignment(reference_data):
    df, r_df = reference_data
    H, L, C, V = (
        df["High"].values,
        df["Low"].values,
        df["Close"].values,
        df["Volume"].values,
    )

    # EMV
    emv, sig = pytafast.EMV(H, L, V, 9)
    assert_aligned(emv, r_df["EMV_emv"].values, "EMV")
    assert_aligned(sig, r_df["EMV_ma"].values, "EMV_ma")

    # DPO, CLV, CHV
    assert_aligned(pytafast.DPO(C, 10), r_df["DPO"].values, "DPO")
    assert_aligned(pytafast.CLV(H, L, C), r_df["CLV"].values, "CLV")
    assert_aligned(pytafast.CHV(H, L, 10), r_df["CHV"].values, "CHV")

    # Other R-consistent indicators
    assert_aligned(pytafast.ZLEMA(C, 30), r_df["ZLEMA"].values, "ZLEMA")
    assert_aligned(pytafast.HMA(C), r_df["HMA"].values, "HMA")
    assert_aligned(pytafast.ALMA(C), r_df["ALMA"].values, "ALMA")
    assert_aligned(pytafast.EVWMA(C, V, 30), r_df["EVWMA"].values, "EVWMA")
    kc_u, kc_m, kc_l = pytafast.keltnerChannels(H, L, C)
    assert_aligned(kc_u, r_df["Keltner_up"].values, "Keltner_up")
    assert_aligned(kc_m, r_df["Keltner_mid"].values, "Keltner_mid")
    assert_aligned(kc_l, r_df["Keltner_dn"].values, "Keltner_dn")
    assert_aligned(pytafast.CMF(H, L, C, V), r_df["CMF"].values, "CMF")
    assert_aligned(pytafast.VHF(C), r_df["VHF"].values, "VHF")
    assert_aligned(pytafast.SNR(H, L, C, 14), r_df["SNR"].values, "SNR")
    dc_h, dc_m, dc_l = pytafast.DonchianChannel(H, L, 10)
    assert_aligned(dc_h, r_df["Donchian_high"].values, "Donchian_high")
    assert_aligned(dc_m, r_df["Donchian_mid"].values, "Donchian_mid")
    assert_aligned(dc_l, r_df["Donchian_low"].values, "Donchian_low")
    gmma = pytafast.GMMA(C)
    for i in range(12):
        assert_aligned(gmma[i], r_df[f"GMMA_{i}"].values, f"GMMA_{i}")


# --- 6. Recursive Convergence & Seed Invariants ---
@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_macd_steady_state_convergence(reference_data):
    """MACD differs only in EMA warmup seeding; outputs converge once seed decays."""
    df, r_df = reference_data
    C = df["Close"].values
    p_macd, _, _ = pytafast.MACD(C, 12, 26, 9)
    r_macd = r_df["MACD_0"].values

    idx = np.where((~np.isnan(p_macd)) & (~np.isnan(r_macd)))[0]
    assert len(idx) >= 10
    tail = idx[-10:]
    if len(C) >= 200:
        np.testing.assert_allclose(p_macd[tail], r_macd[tail], rtol=1e-5, atol=1e-5)
    else:
        head_err = abs(p_macd[idx[0]] - r_macd[idx[0]])
        tail_err = np.max(np.abs(p_macd[tail] - r_macd[tail]))
        assert tail_err < head_err
        np.testing.assert_allclose(p_macd[tail], r_macd[tail], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_smi_steady_state_convergence(reference_data):
    """SMI differs only in leading NA backfill before double EMA; tail converges."""
    df, r_df = reference_data
    H, L, C = df["High"].values, df["Low"].values, df["Close"].values
    p_smi, _ = pytafast.SMI(H, L, C, 13, 2, 25, 9)
    r_smi = r_df["SMI_smi"].values

    idx = np.where((~np.isnan(p_smi)) & (~np.isnan(r_smi)))[0]
    assert len(idx) >= 10
    tail = idx[-10:]
    if len(C) >= 200:
        np.testing.assert_allclose(p_smi[tail], r_smi[tail], rtol=1e-5, atol=1e-5)
    else:
        head_err = abs(p_smi[idx[0]] - r_smi[idx[0]])
        tail_err = np.max(np.abs(p_smi[tail] - r_smi[tail]))
        assert tail_err < head_err
        np.testing.assert_allclose(p_smi[tail], r_smi[tail], rtol=1e-2, atol=0.1)


@pytest.mark.parametrize("reference_data", DATA_FILES, indirect=True)
def test_cmo_initial_seed_and_bounds(reference_data):
    """TA-Lib CMO (Wilder) and TTR CMO (rolling sum) share the exact initial n-bar sum."""
    df, r_df = reference_data
    C = df["Close"].values
    p_cmo = pytafast.CMO(C, 14)
    r_cmo = r_df["CMO"].values

    idx = np.where((~np.isnan(p_cmo)) & (~np.isnan(r_cmo)))[0]
    assert len(idx) > 0
    np.testing.assert_allclose(p_cmo[idx[0]], r_cmo[idx[0]], rtol=1e-10, atol=1e-10)
    valid = p_cmo[~np.isnan(p_cmo)]
    assert np.all((valid >= -100.0) & (valid <= 100.0))
