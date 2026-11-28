.PHONY: all setup lint test test-all results figures report viewer media clean \
        estimator margins benchmark timing relaxed-hover demos failure-mc false-alarms export-c

all: results figures report viewer media

setup:
	uv sync
	cd viewer && npm ci --no-audit --no-fund

lint:
	uv run ruff check .

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

estimator margins benchmark timing relaxed-hover demos failure-mc false-alarms:
	uv run ftquad experiment $@

export-c:
	uv run ftquad export-c

results: estimator margins benchmark relaxed-hover demos failure-mc false-alarms timing export-c

figures:
	uv run ftquad figures

report:
	uv run ftquad report

viewer:
	uv run ftquad export-viewer
	cd viewer && npm ci --no-audit --no-fund && npm run build

media: viewer
	uv run --group media playwright install chromium
	uv run --group media python tools/capture.py check
	uv run --group media python tools/capture.py media

clean:
	rm -rf build results/logs viewer/node_modules .pytest_cache .ruff_cache
