UV ?= uv

.DEFAULT_GOAL := help
.PHONY: help install build stub wheel sdist dist test bench check fmt docs graph clean clean-all

help:
	@printf "Usage: make <target>\n\n"
	@printf "Build & Package:\n"
	@printf "  install    Sync dependencies and install editable package\n"
	@printf "  build      Recompile C++ extension and regenerate stubs\n"
	@printf "  stub       Build extension and sync pytafast_ext.pyi into src/\n"
	@printf "  wheel      Build binary wheel into dist/\n"
	@printf "  sdist      Build source distribution into dist/\n"
	@printf "  dist       Build both wheel and sdist into dist/\n\n"
	@printf "Quality & Docs:\n"
	@printf "  test       Run pytest suite (excluding benchmarks)\n"
	@printf "  bench      Run benchmark suite\n"
	@printf "  check      Run ty type checks and ruff format check\n"
	@printf "  fmt        Format Python files with ruff\n"
	@printf "  docs       Build Sphinx HTML documentation\n"
	@printf "  graph      Rebuild .codegraph knowledge graph\n\n"
	@printf "Cleanup:\n"
	@printf "  clean      Remove build artifacts, caches, and generated files\n"
	@printf "  clean-all  Run clean and also remove .venv/\n"

install:
	$(UV) sync --all-groups

build:
	$(UV) sync --all-groups --reinstall-package pytafast

stub: build
	$(UV) run python -c "import shutil; from pathlib import Path; import pytafast.pytafast_ext as ext; shutil.copyfile(Path(ext.__file__).with_name('pytafast_ext.pyi'), 'src/pytafast/pytafast_ext.pyi')"

wheel:
	$(UV) build --wheel

sdist:
	$(UV) build --sdist

dist:
	$(UV) build

test:
	$(UV) run pytest --ignore=tests/test_benchmark.py -q

bench:
	$(UV) run pytest tests/test_benchmark.py -v

check:
	$(UV) run ty check src/
	$(UV) run ruff format --check src/ tests/

fmt:
	$(UV) run ruff format src/ tests/

docs:
	$(UV) run make -C docs html

graph:
	codegraph build . -e third_party -e docs -e data -e scripts --report-language zh

clean:
	rm -rf build dist wheels wheelhouse docs/_build compile_commands.json \
		third_party/ta-lib/include/ta_config.h \
		.pytest_cache .ruff_cache .benchmarks .cache \
		.coverage coverage.xml htmlcov \
		*.egg-info src/*.egg-info \
		src/pytafast/*.so src/pytafast/*.pyd \
		.DS_Store
	find . -maxdepth 1 \( -name '*.png' -o -name '*.html' \) -delete
	find src tests scripts docs -name '__pycache__' -type d -exec rm -rf {} +
	find src tests scripts docs \( -name '*.pyc' -o -name '*.pyo' -o -name '.DS_Store' \) -delete

clean-all: clean
	rm -rf .venv
