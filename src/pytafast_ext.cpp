// pytafast_ext - Main module definition
#include "bindings.h"
#include "common.h"
#include <atomic>
#include <mutex>

static std::once_flag ta_init_flag;
static std::atomic<bool> ta_initialized{false};

void initialize() {
  std::call_once(ta_init_flag, []() {
    TA_RetCode retcode = TA_Initialize();
    check_ta_retcode(retcode, "TA_Initialize");
    ta_initialized.store(true, std::memory_order_release);
  });
}

void shutdown() {
  if (ta_initialized.exchange(false, std::memory_order_acq_rel)) {
    TA_RetCode retcode = TA_Shutdown();
    check_ta_retcode(retcode, "TA_Shutdown");
  }
}

NB_MODULE(pytafast_ext, m) {
  m.doc() = "TA-Lib wrapper using nanobind";

  nb::exception<ta_error>(m, "TALibError");

  nb::enum_<TA_MAType>(m, "MAType")
      .value("SMA", TA_MAType_SMA)
      .value("EMA", TA_MAType_EMA)
      .value("WMA", TA_MAType_WMA)
      .value("DEMA", TA_MAType_DEMA)
      .value("TEMA", TA_MAType_TEMA)
      .value("TRIMA", TA_MAType_TRIMA)
      .value("KAMA", TA_MAType_KAMA)
      .value("MAMA", TA_MAType_MAMA)
      .value("T3", TA_MAType_T3);

  bind_overlap(m);
  bind_momentum(m);
  bind_volatility(m);
  bind_volume(m);
  bind_statistic(m);
  bind_price_transform(m);
  bind_math_operator(m);
  bind_math_transform(m);
  bind_cycle(m);
  bind_candlestick(m);

  m.def("initialize", &initialize);
  m.def("shutdown", &shutdown);
}
