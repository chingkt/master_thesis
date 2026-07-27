FILE := main
OUT  := build
LATEXMK ?= $(or $(shell command -v latexmk 2>/dev/null),$(lastword $(sort $(wildcard $(HOME)/Library/TeXLive/*/bin/*/latexmk))))
TEXBIN := $(dir $(LATEXMK))

.PHONY: check-latexmk
check-latexmk:
	@test -n "$(LATEXMK)" || { echo "latexmk not found; install TeX Live or set LATEXMK=/path/to/latexmk"; exit 1; }

.PHONY: figures
figures:
	./scripts/sync-cochrane-visuals.sh

.PHONY: pdf
pdf: check-latexmk figures
	PATH="$(TEXBIN):$$PATH" "$(LATEXMK)" -interaction=nonstopmode -outdir=$(OUT) -pdf -halt-on-error $(FILE)

.PHONY: watch
watch: check-latexmk figures
	PATH="$(TEXBIN):$$PATH" "$(LATEXMK)" -interaction=nonstopmode -outdir=$(OUT) -pdf -pvc -halt-on-error $(FILE)

.PHONY: clean
clean:
	rm -rf $(filter-out $(OUT)/$(FILE).pdf, $(wildcard $(OUT)/*))

.PHONY: purge
purge:
	rm -rf $(OUT)
