cmake_minimum_required(VERSION 3.18...3.30)
project(pytafast VERSION 0.6.0)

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
  LTO
  NOMINSIZE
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

# Install extension in package
install(TARGETS pytafast_ext DESTINATION pytafast)

if(NOT CMAKE_CROSSCOMPILING)
  nanobind_add_stub(
    pytafast_ext_stub
    MODULE pytafast_ext
    OUTPUT pytafast_ext.pyi
    MARKER_FILE py.typed
    PYTHON_PATH $<TARGET_FILE_DIR:pytafast_ext>
    DEPENDS pytafast_ext
  )
  install(
    FILES
      ${CMAKE_CURRENT_BINARY_DIR}/pytafast_ext.pyi
      ${CMAKE_CURRENT_BINARY_DIR}/py.typed
    DESTINATION pytafast
  )
endif()
