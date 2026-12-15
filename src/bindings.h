#pragma once

#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_overlap(nb::module_ &m);
void bind_momentum(nb::module_ &m);
void bind_volatility(nb::module_ &m);
void bind_price_transform(nb::module_ &m);
void bind_volume(nb::module_ &m);
void bind_statistic(nb::module_ &m);
void bind_math_operator(nb::module_ &m);
void bind_math_transform(nb::module_ &m);
void bind_cycle(nb::module_ &m);
void bind_candlestick(nb::module_ &m);
