PY ?= python

.PHONY: install test test-all lint sim train ablate report all quick stream replay golden cpp clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

test-all:
	$(PY) -m pytest -q -m "slow or integration or not slow"

lint:
	$(PY) -m ruff check abraxas tests

sim:
	$(PY) -m abraxas sim --batch --out data/sim

train:
	$(PY) -m abraxas train --build --final --out models

ablate:
	$(PY) -m abraxas ablate

report:
	$(PY) -m abraxas report

all:
	$(PY) -m abraxas all

quick:
	$(PY) -m abraxas all --quick

stream:
	$(PY) run_stream.py --ssl

replay:
	$(PY) -m abraxas replay tests/fixtures/session_small.jsonl --serve

golden:
	$(PY) -m abraxas export-golden --out tests/golden

cpp:
	cmake -S cpp -B build/cpp -DABRAXAS_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp && ctest --test-dir build/cpp --output-on-failure

clean:
	rm -rf build .pytest_cache .ruff_cache
