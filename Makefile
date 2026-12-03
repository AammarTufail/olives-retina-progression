# Convenience targets for macOS/Linux (Windows: use scripts\*.ps1 or *.bat).
# Runs inside the conda env written to .conda-env by the setup script (override: make demo ENV=myenv).
ENV ?= $(shell cat .conda-env 2>/dev/null || echo olives-retina)
PY  := conda run --no-capture-output -n $(ENV) python
OS  := $(shell [ "$$(uname)" = Darwin ] && echo mac || echo linux)

.PHONY: setup setup-images setup-all demo labels full inspect test clean
setup:        ; ./scripts/setup_$(OS).sh
setup-images: ; ./scripts/setup_$(OS).sh --images
setup-all:    ; ./scripts/setup_$(OS).sh --all
demo:         ; ./scripts/run_$(OS).sh demo
labels:       ; ./scripts/run_$(OS).sh labels
full:         ; ./scripts/run_$(OS).sh full
inspect:      ; ./scripts/run_$(OS).sh inspect
test:         ; $(PY) -m pytest -q
clean:        ; rm -rf data/demo results/demo data/interim data/processed results/*.json results/figures
