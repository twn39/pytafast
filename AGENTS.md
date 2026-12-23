# pytafast

**Context Date:** March 2026

A high-performance Python wrapper for the `ta-lib` C library using `nanobind`.

## Project Overview

- **Core Technology:** Uses `nanobind` for efficient C++/Python bindings and `scikit-build-core` for the build system.
- **Architecture:**
    - A C++ extension (`pytafast_ext`) wraps the raw `ta-lib` functions, organized into category-specific source files.
    - A Python layer (`pytafast`) provides a high-level API that supports both `numpy` arrays and `pandas` Series, using factory functions to minimize boilerplate.
    - An async namespace (`pytafast.aio`) is built inline as a virtual submodule using `types.ModuleType`, providing `asyncio`-compatible wrappers via `asyncio.to_thread`. No separate file — all generated from sync functions at import time.
- **Source Control:** 
    - `GEMINI.md` is **not to be added to .gitignore**, yet it must **never be committed** to the git repository.
    - `third_party/ta-lib`, `third_party/nanobind`, `third_party/quantmod`, and `third_party/TTR` are **git submodules** (`shallow = true`) and should be included in the git index.

- **Key Features:**
    - Preservation of `pandas.Series` metadata (index).
    - Automatic `TA_Initialize()` and `TA_Shutdown()` management via `atexit`.
    - Performance-oriented, utilizing `nb::ndarray` for zero-copy data access where possible.
    - GIL release in all C++ functions for true parallelism.
    - Input array length validation in C++ to prevent segfaults.
    - `_ensure_array` fast path skips `np.ascontiguousarray` when input is already `float64` C-contiguous.

## Building and Running

### Prerequisites

- C++ compiler (supporting C++17 or later)
- CMake (3.15+)
- Python (3.11+)

### Installation

For development, it is recommended to use `uv` or `pip` in editable mode:

```bash
# Using uv (recommended)
uv pip install -v -e .

# Using pip
pip install -v -e .
```

The `-v` flag is helpful to see the CMake build output.

### Testing

Tests are managed with `pytest`. The test suite compares all function outputs against the official `TA-Lib` Python package.

```bash
# Run all tests
uv run pytest

# Run tests with verbose output
uv run pytest -v

# Run benchmarks
uv run pytest tests/test_benchmark.py -v
```

## Development Conventions

### Project Structure

```
src/
├── common.h               # Shared types (DoubleArrayIN/OUT), constants, helpers (check_ta_retcode, alloc_output)
├── pytafast_ext.cpp        # nanobind module definition, forward declarations, and bindings
├── overlap.cpp             # Overlap Studies: SMA, EMA, BBANDS, DEMA, KAMA, MA, T3, TEMA, TRIMA, WMA, MIDPOINT, SAR
├── momentum.cpp            # Momentum: RSI, MACD, ADX, CCI, ROC, STOCH, MOM, WILLR, MFI, CMO, DX, APO, PPO, etc.
├── volatility.cpp          # Volatility: ATR, NATR, TRANGE, STDDEV
├── price_transform.cpp     # Price Transform: AVGPRICE, MEDPRICE, TYPPRICE, WCLPRICE, MIDPRICE
├── volume.cpp              # Volume: OBV, AD, ADOSC
├── statistic.cpp           # Statistics: BETA, CORREL, LINEARREG*, TSF, VAR, AVGDEV, MIN, MAX, SUM, MINMAX, MINMAXINDEX
├── math_operator.cpp       # Math Operators: ADD, SUB, MULT, DIV
├── math_transform.cpp      # Math Transforms: ACOS, ASIN, ATAN, CEIL, COS, COSH, EXP, FLOOR, LN, LOG10, SIN, SINH, SQRT, TAN, TANH
├── cycle.cpp               # Cycle: HT_DCPERIOD, HT_DCPHASE, HT_PHASOR, HT_SINE, HT_TRENDLINE, HT_TRENDMODE
├── candlestick.cpp         # Candlestick Patterns: 61 CDL* functions (macros for standard + penetration variants)
└── pytafast/
    ├── __init__.py          # Public Python API facade, TA-Lib wrappers, lazy Chart, atexit lifecycle
    ├── _core.py             # Single-pass input preparation, factories, valid-mask helper, aio builder
    ├── _custom.py           # Pure-Python R/TTR-consistent composite indicators
    ├── plotting/            # Interactive charting package (chart.py, plotters.py, registry.py)
    ├── aio.pyi              # Type stubs for virtual pytafast.aio submodule
    └── pytafast_ext.pyi     # Type stubs for the C++ extension module
```

- `data/`: Stores data files.
- `scripts/`: Stores scripts.
- `third_party/`: Contains source code for third-party libraries (all managed as shallow git submodules).
    - `ta-lib/`: Git submodule (C library).
    - `nanobind/`: Git submodule (C++/Python binding library).
    - `quantmod/`: Git submodule (R reference source).
    - `TTR/`: Git submodule (R reference source).
- `tests/`: Contains `pytest` test cases and benchmarks.

### Coding Standards

- **General:**
    - Comment the 'why', not the 'how'.
    - **Shell Compatibility:** Prohibit using `cat <<EOF` (or similar heredoc) for writing files, as it is incompatible with `fish` shell. Use `printf` or the `write_file` tool instead.
- **C++:**
    - **Skill Requirement:** Before implementing C++ features or modifying C++ code, you MUST activate and follow the `nanobind-expert`, `gsl-reference`, and `cpp-best-practices` skills.
    - Use `nanobind` (`nb::ndarray`) for array passing.
    - Use `check_ta_retcode` to handle `TA_RetCode` and raise appropriate Python exceptions.
    - Ensure memory safety by using `nb::capsule` for data ownership when returning arrays allocated in C++.
    - Use `nb::gil_scoped_release` in compute sections for parallelism.
    - Use macros (`CDL_FUNC`, `CDL_FUNC_PEN`, `MATH_TRANSFORM_FUNC`) to reduce boilerplate for repetitive function patterns.
    - Validate input array lengths match for multi-input functions (throw `std::runtime_error` on mismatch).
- **Python:**
    - Module-level pandas detection (`_HAS_PANDAS`), no try/except per function call.
    - `_ensure_array` for efficient input conversion with fast path for already-compatible arrays.
    - Factory functions for generating repetitive wrappers:
        - `_make_single(name, default_timeperiod)` — single-input + timeperiod
        - `_make_single_no_params(name)` — single-input, no params
        - `_make_hlc(name, default_timeperiod)` — HLC + timeperiod
        - `_make_hl(name, default_timeperiod)` — HL + timeperiod
        - `_make_dual(name, default_timeperiod)` — dual-input + timeperiod
        - `_make_dual_no_params(name)` — dual-input, no params
        - `_make_cdl_standard(name)` — OHLC candlestick pattern
        - `_make_cdl_penetration(name, default_pen)` — OHLC + penetration param
        - `_make_math_transform(name)` — single-input math function
    - Async wrappers auto-generated via `_make_async(sync_fn)` and attached to a `types.ModuleType("pytafast.aio")` object, registered in `sys.modules`. No separate `aio.py` file.
- **Testing:**
    - Always compare results against the official `TA-Lib` Python package for verification.
    - Use `pytest.mark.parametrize` for testing groups of similar functions.
    - Benchmark tests in `tests/test_benchmark.py` using `pytest-benchmark`.

## codegraph

This project maintains a codebase knowledge graph at `.codegraph/`.

### Guidelines for AI Agents (Antigravity, Claude Code, Cursor, Roo Code, etc.)

You MUST follow these rules when working in this codebase:

1. **Prioritize the Knowledge Graph**:
   - Before answering architecture, design, or codebase structure questions, you **MUST** read [.codegraph/README.md](.codegraph/README.md) to understand the system overview, god nodes, and logical community structure.
   - Use [.codegraph/components/](.codegraph/components/) and [.codegraph/nodes/](.codegraph/nodes/) to navigate component boundaries, file relationships, and symbol definitions. This is much faster and more token-efficient than reading raw source files directly.

2. **AI Architectural Insights**:
   - Check [.codegraph/README.md](.codegraph/README.md) for a section titled `AI Architectural Insights`.
   - If this section is missing, incomplete, or contains placeholders, read [.codegraph/AGENT_PROMPT.md](.codegraph/AGENT_PROMPT.md), perform a deep architectural analysis of the project, and write your report into that section. Do not overwrite other sections.

3. **Keep Graph Sync'd**:
   - Whenever you create, delete, or modify code files, you **SHOULD** remind the user to run `make graph` (or `codegraph build . -e third_party -e docs -e data -e scripts`) to rebuild the knowledge graph and keep it current.
   - When running the build command, exclude irrelevant or generated directories (e.g., third-party dependencies, build folders, scripts, or documentation) using the `-e`/`--exclude` flag to keep the graph focused and clean.

## codegraph-gen

This project maintains a codebase knowledge graph at `.codegraph/`.

### Guidelines for AI Agents (Antigravity, Claude Code, Cursor, Roo Code, etc.)

You MUST follow these rules when working in this codebase:

1. **Prioritize the Knowledge Graph**:
   - Before answering architecture, design, or codebase structure questions, you **MUST** read [.codegraph/README.md](.codegraph/README.md) to understand the system overview, god nodes, and logical community structure.
   - Use [.codegraph/components/](.codegraph/components/) and [.codegraph/nodes/](.codegraph/nodes/) to navigate component boundaries, file relationships, and symbol definitions. This is much faster and more token-efficient than reading raw source files directly.

2. **AI Architectural Insights**:
   - Check [.codegraph/README.md](.codegraph/README.md) for a section titled `AI Architectural Insights`.
   - If this section is missing, incomplete, or contains placeholders, read [.codegraph/AGENT_PROMPT.md](.codegraph/AGENT_PROMPT.md), perform a deep architectural analysis of the project, and write your report into that section. Do not overwrite other sections.

3. **Keep Graph Sync'd**:
   - Whenever you create, delete, or modify code files, you **SHOULD** remind the user to run `codegraph build .` to rebuild the knowledge graph and keep it current.
   - When running the build command, exclude irrelevant or generated directories (e.g., third-party dependencies, build folders, or documentation) using the `-e`/`--exclude` flag to keep the graph focused and clean (e.g., `codegraph build . -e third_party/`).
