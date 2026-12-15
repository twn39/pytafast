cmake_minimum_required(VERSION 3.18...3.30)
project(pytafast VERSION 0.5.3)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build only the static ta-lib archive
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/ta-lib)

# include Microsoft GSL (Guidelines Support Library)
include(FetchContent)
FetchContent_Declare(
    Microsoft_GSL
    GIT_REPOSITORY https://github.com/microsoft/GSL.git
    GIT_TAG v5.0.1
)
FetchContent_MakeAvailable(Microsoft_GSL)

# include nanobind
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
add_subdirectory(third_party/nanobind)

# The main python module
nanobind_add_module(pytafast_ext
  FREE_THREADED
  src/pytafast_ext.cpp
  src/overlap.cpp
  src/momentum.cpp
  src/volatility.cpp
  src/price_transform.cpp
  src/volume.cpp
  src/statistic.cpp
  src/math_operator.cpp
  src/math_transform.cpp
  src/cycle.cpp
  src/candlestick.cpp
)
target_include_directories(pytafast_ext PRIVATE src)

# Link against ta-lib and GSL
target_link_libraries(pytafast_ext PRIVATE ta-lib-static GSL)

# Enable Interprocedural Optimization (LTO) if supported
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT error)
if(ipo_supported)
    set_property(TARGET pytafast_ext PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# Additional compiler optimizations for Release builds
if(MSVC)
    target_compile_options(pytafast_ext PRIVATE $<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/Oi>)
else()
    target_compile_options(pytafast_ext PRIVATE $<$<CONFIG:Release>:-O3>)
endif()

# Install extension in package
install(TARGETS pytafast_ext DESTINATION pytafast)
