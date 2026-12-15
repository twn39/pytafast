// Candlestick Pattern Recognition Functions
// All take OHLC input, output integer array (100, -100, or 0)
#include "bindings.h"
#include "common.h"

using IntArrayOUT = nb::ndarray<int, nb::numpy, nb::ndim<1>>;

// Macro for standard CDL functions (OHLC → int, no extra params)
#define CDL_FUNC(NAME, TA_FUNC)                                                \
  IntArrayOUT NAME(DoubleArrayIN inOpen, DoubleArrayIN inHigh,                 \
                   DoubleArrayIN inLow, DoubleArrayIN inClose) {               \
    if (inOpen.size() == 0) return IntArrayOUT(nullptr, {0}, nb::handle());    \
    check_lengths(#NAME, inOpen.shape(0),                                      \
                  {inHigh.shape(0), inLow.shape(0), inClose.shape(0)});        \
    size_t size = inOpen.shape(0);                                             \
    int lookback = TA_FUNC##_Lookback();                                       \
    auto [outData, owner] = alloc_int_output(size, lookback);                  \
    int outBegIdx = 0, outNBElement = 0;                                       \
    TA_RetCode retCode;                                                        \
    {                                                                          \
      nb::gil_scoped_release release;                                          \
      retCode = TA_FUNC(0, gsl::narrow<int>(size - 1), inOpen.data(),          \
                        inHigh.data(), inLow.data(), inClose.data(),           \
                        &outBegIdx, &outNBElement, outData.get() + lookback);  \
    }                                                                          \
    check_ta_retcode(retCode, #TA_FUNC);                                       \
    return IntArrayOUT(outData.get(), {size}, owner);                          \
  }

// Macro for CDL functions with penetration parameter
#define CDL_FUNC_PEN(NAME, TA_FUNC, DEFAULT_PEN)                               \
  IntArrayOUT NAME(DoubleArrayIN inOpen, DoubleArrayIN inHigh,                 \
                   DoubleArrayIN inLow, DoubleArrayIN inClose,                 \
                   double optInPenetration = DEFAULT_PEN) {                    \
    if (inOpen.size() == 0) return IntArrayOUT(nullptr, {0}, nb::handle());    \
    check_lengths(#NAME, inOpen.shape(0),                                      \
                  {inHigh.shape(0), inLow.shape(0), inClose.shape(0)});        \
    size_t size = inOpen.shape(0);                                             \
    int lookback = TA_FUNC##_Lookback(optInPenetration);                       \
    auto [outData, owner] = alloc_int_output(size, lookback);                  \
    int outBegIdx = 0, outNBElement = 0;                                       \
    TA_RetCode retCode;                                                        \
    {                                                                          \
      nb::gil_scoped_release release;                                          \
      retCode =                                                                \
          TA_FUNC(0, gsl::narrow<int>(size - 1), inOpen.data(), inHigh.data(), \
                  inLow.data(), inClose.data(), optInPenetration, &outBegIdx,  \
                  &outNBElement, outData.get() + lookback);                    \
    }                                                                          \
    check_ta_retcode(retCode, #TA_FUNC);                                       \
    return IntArrayOUT(outData.get(), {size}, owner);                          \
  }

// Standard CDL functions (no extra params)
CDL_FUNC(cdl2crows, TA_CDL2CROWS)
CDL_FUNC(cdl3blackcrows, TA_CDL3BLACKCROWS)
CDL_FUNC(cdl3inside, TA_CDL3INSIDE)
CDL_FUNC(cdl3linestrike, TA_CDL3LINESTRIKE)
CDL_FUNC(cdl3outside, TA_CDL3OUTSIDE)
CDL_FUNC(cdl3starsinsouth, TA_CDL3STARSINSOUTH)
CDL_FUNC(cdl3whitesoldiers, TA_CDL3WHITESOLDIERS)
CDL_FUNC(cdladvanceblock, TA_CDLADVANCEBLOCK)
CDL_FUNC(cdlbelthold, TA_CDLBELTHOLD)
CDL_FUNC(cdlbreakaway, TA_CDLBREAKAWAY)
CDL_FUNC(cdlclosingmarubozu, TA_CDLCLOSINGMARUBOZU)
CDL_FUNC(cdlconcealbabyswall, TA_CDLCONCEALBABYSWALL)
CDL_FUNC(cdlcounterattack, TA_CDLCOUNTERATTACK)
CDL_FUNC(cdldoji, TA_CDLDOJI)
CDL_FUNC(cdldojistar, TA_CDLDOJISTAR)
CDL_FUNC(cdldragonflydoji, TA_CDLDRAGONFLYDOJI)
CDL_FUNC(cdlengulfing, TA_CDLENGULFING)
CDL_FUNC(cdlgapsidesidewhite, TA_CDLGAPSIDESIDEWHITE)
CDL_FUNC(cdlgravestonedoji, TA_CDLGRAVESTONEDOJI)
CDL_FUNC(cdlhammer, TA_CDLHAMMER)
CDL_FUNC(cdlhangingman, TA_CDLHANGINGMAN)
CDL_FUNC(cdlharami, TA_CDLHARAMI)
CDL_FUNC(cdlharamicross, TA_CDLHARAMICROSS)
CDL_FUNC(cdlhighwave, TA_CDLHIGHWAVE)
CDL_FUNC(cdlhikkake, TA_CDLHIKKAKE)
CDL_FUNC(cdlhikkakemod, TA_CDLHIKKAKEMOD)
CDL_FUNC(cdlhomingpigeon, TA_CDLHOMINGPIGEON)
CDL_FUNC(cdlidentical3crows, TA_CDLIDENTICAL3CROWS)
CDL_FUNC(cdlinneck, TA_CDLINNECK)
CDL_FUNC(cdlinvertedhammer, TA_CDLINVERTEDHAMMER)
CDL_FUNC(cdlkicking, TA_CDLKICKING)
CDL_FUNC(cdlkickingbylength, TA_CDLKICKINGBYLENGTH)
CDL_FUNC(cdlladderbottom, TA_CDLLADDERBOTTOM)
CDL_FUNC(cdllongleggeddoji, TA_CDLLONGLEGGEDDOJI)
CDL_FUNC(cdllongline, TA_CDLLONGLINE)
CDL_FUNC(cdlmarubozu, TA_CDLMARUBOZU)
CDL_FUNC(cdlmatchinglow, TA_CDLMATCHINGLOW)
CDL_FUNC(cdlonneck, TA_CDLONNECK)
CDL_FUNC(cdlpiercing, TA_CDLPIERCING)
CDL_FUNC(cdlrickshawman, TA_CDLRICKSHAWMAN)
CDL_FUNC(cdlrisefall3methods, TA_CDLRISEFALL3METHODS)
CDL_FUNC(cdlseparatinglines, TA_CDLSEPARATINGLINES)
CDL_FUNC(cdlshootingstar, TA_CDLSHOOTINGSTAR)
CDL_FUNC(cdlshortline, TA_CDLSHORTLINE)
CDL_FUNC(cdlspinningtop, TA_CDLSPINNINGTOP)
CDL_FUNC(cdlstalledpattern, TA_CDLSTALLEDPATTERN)
CDL_FUNC(cdlsticksandwich, TA_CDLSTICKSANDWICH)
CDL_FUNC(cdltakuri, TA_CDLTAKURI)
CDL_FUNC(cdltasukigap, TA_CDLTASUKIGAP)
CDL_FUNC(cdlthrusting, TA_CDLTHRUSTING)
CDL_FUNC(cdltristar, TA_CDLTRISTAR)
CDL_FUNC(cdlunique3river, TA_CDLUNIQUE3RIVER)
CDL_FUNC(cdlupsidegap2crows, TA_CDLUPSIDEGAP2CROWS)
CDL_FUNC(cdlxsidegap3methods, TA_CDLXSIDEGAP3METHODS)

// CDL functions with penetration parameter
CDL_FUNC_PEN(cdlabandonedbaby, TA_CDLABANDONEDBABY, 0.3)
CDL_FUNC_PEN(cdldarkcloudcover, TA_CDLDARKCLOUDCOVER, 0.5)
CDL_FUNC_PEN(cdleveningdojistar, TA_CDLEVENINGDOJISTAR, 0.3)
CDL_FUNC_PEN(cdleveningstar, TA_CDLEVENINGSTAR, 0.3)
CDL_FUNC_PEN(cdlmathold, TA_CDLMATHOLD, 0.5)
CDL_FUNC_PEN(cdlmorningdojistar, TA_CDLMORNINGDOJISTAR, 0.3)
CDL_FUNC_PEN(cdlmorningstar, TA_CDLMORNINGSTAR, 0.3)

#undef CDL_FUNC
#undef CDL_FUNC_PEN

void bind_candlestick(nb::module_ &m) {
  using namespace nb::literals;

#define CDL_BIND(NAME, FUNC)                                                   \
  m.def(#NAME, &FUNC, "inOpen"_a, "inHigh"_a, "inLow"_a, "inClose"_a)
  CDL_BIND(CDL2CROWS, cdl2crows);
  CDL_BIND(CDL3BLACKCROWS, cdl3blackcrows);
  CDL_BIND(CDL3INSIDE, cdl3inside);
  CDL_BIND(CDL3LINESTRIKE, cdl3linestrike);
  CDL_BIND(CDL3OUTSIDE, cdl3outside);
  CDL_BIND(CDL3STARSINSOUTH, cdl3starsinsouth);
  CDL_BIND(CDL3WHITESOLDIERS, cdl3whitesoldiers);
  CDL_BIND(CDLADVANCEBLOCK, cdladvanceblock);
  CDL_BIND(CDLBELTHOLD, cdlbelthold);
  CDL_BIND(CDLBREAKAWAY, cdlbreakaway);
  CDL_BIND(CDLCLOSINGMARUBOZU, cdlclosingmarubozu);
  CDL_BIND(CDLCONCEALBABYSWALL, cdlconcealbabyswall);
  CDL_BIND(CDLCOUNTERATTACK, cdlcounterattack);
  CDL_BIND(CDLDOJI, cdldoji);
  CDL_BIND(CDLDOJISTAR, cdldojistar);
  CDL_BIND(CDLDRAGONFLYDOJI, cdldragonflydoji);
  CDL_BIND(CDLENGULFING, cdlengulfing);
  CDL_BIND(CDLGAPSIDESIDEWHITE, cdlgapsidesidewhite);
  CDL_BIND(CDLGRAVESTONEDOJI, cdlgravestonedoji);
  CDL_BIND(CDLHAMMER, cdlhammer);
  CDL_BIND(CDLHANGINGMAN, cdlhangingman);
  CDL_BIND(CDLHARAMI, cdlharami);
  CDL_BIND(CDLHARAMICROSS, cdlharamicross);
  CDL_BIND(CDLHIGHWAVE, cdlhighwave);
  CDL_BIND(CDLHIKKAKE, cdlhikkake);
  CDL_BIND(CDLHIKKAKEMOD, cdlhikkakemod);
  CDL_BIND(CDLHOMINGPIGEON, cdlhomingpigeon);
  CDL_BIND(CDLIDENTICAL3CROWS, cdlidentical3crows);
  CDL_BIND(CDLINNECK, cdlinneck);
  CDL_BIND(CDLINVERTEDHAMMER, cdlinvertedhammer);
  CDL_BIND(CDLKICKING, cdlkicking);
  CDL_BIND(CDLKICKINGBYLENGTH, cdlkickingbylength);
  CDL_BIND(CDLLADDERBOTTOM, cdlladderbottom);
  CDL_BIND(CDLLONGLEGGEDDOJI, cdllongleggeddoji);
  CDL_BIND(CDLLONGLINE, cdllongline);
  CDL_BIND(CDLMARUBOZU, cdlmarubozu);
  CDL_BIND(CDLMATCHINGLOW, cdlmatchinglow);
  CDL_BIND(CDLONNECK, cdlonneck);
  CDL_BIND(CDLPIERCING, cdlpiercing);
  CDL_BIND(CDLRICKSHAWMAN, cdlrickshawman);
  CDL_BIND(CDLRISEFALL3METHODS, cdlrisefall3methods);
  CDL_BIND(CDLSEPARATINGLINES, cdlseparatinglines);
  CDL_BIND(CDLSHOOTINGSTAR, cdlshootingstar);
  CDL_BIND(CDLSHORTLINE, cdlshortline);
  CDL_BIND(CDLSPINNINGTOP, cdlspinningtop);
  CDL_BIND(CDLSTALLEDPATTERN, cdlstalledpattern);
  CDL_BIND(CDLSTICKSANDWICH, cdlsticksandwich);
  CDL_BIND(CDLTAKURI, cdltakuri);
  CDL_BIND(CDLTASUKIGAP, cdltasukigap);
  CDL_BIND(CDLTHRUSTING, cdlthrusting);
  CDL_BIND(CDLTRISTAR, cdltristar);
  CDL_BIND(CDLUNIQUE3RIVER, cdlunique3river);
  CDL_BIND(CDLUPSIDEGAP2CROWS, cdlupsidegap2crows);
  CDL_BIND(CDLXSIDEGAP3METHODS, cdlxsidegap3methods);
#undef CDL_BIND

#define CDL_BIND_PEN(NAME, FUNC, DEF)                                          \
  m.def(#NAME, &FUNC, "inOpen"_a, "inHigh"_a, "inLow"_a, "inClose"_a,          \
        "penetration"_a = DEF)
  CDL_BIND_PEN(CDLABANDONEDBABY, cdlabandonedbaby, 0.3);
  CDL_BIND_PEN(CDLDARKCLOUDCOVER, cdldarkcloudcover, 0.5);
  CDL_BIND_PEN(CDLEVENINGDOJISTAR, cdleveningdojistar, 0.3);
  CDL_BIND_PEN(CDLEVENINGSTAR, cdleveningstar, 0.3);
  CDL_BIND_PEN(CDLMATHOLD, cdlmathold, 0.5);
  CDL_BIND_PEN(CDLMORNINGDOJISTAR, cdlmorningdojistar, 0.3);
  CDL_BIND_PEN(CDLMORNINGSTAR, cdlmorningstar, 0.3);
#undef CDL_BIND_PEN
}
