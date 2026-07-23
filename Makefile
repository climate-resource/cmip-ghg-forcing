# Makefile to help automate key steps

.DEFAULT_GOAL := help
# Will likely fail on Windows, but Makefiles are in general not Windows
# compatible so we're not too worried
TEMP_FILE := $(shell mktemp)

# A helper script to get short descriptions of each target in the Makefile
define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([\$$\(\)a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-30s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT


help:  ## print short description of each target
	@python3 -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)


.PHONY: pre-commit
pre-commit:  ## run pre-commit on all files in the repository
	pixi run pre-commit run --all-files

.PHONY: test
test:  ## run the test suite
	pixi run pytest tests/

.PHONY: virtual-environment
virtual-environment:  ## update virtual environment, create a new one if it doesn't already exist
	pixi install
	pixi run pre-commit install

.PHONY: check-config
check-config:
	@if [ -z "$(CONFIG)" ]; then \
		echo "Error: CONFIG is not set. Usage: make <target> CONFIG=config_ch4.yaml (or config_co2.yaml)"; \
		exit 1; \
	fi

.PHONY: download
download: check-config  ## download raw ground-based and satellite data. Usage: make download CONFIG=config_ch4.yaml
	pixi run python3 src/local/download/main.py --config $(CONFIG)

.PHONY: visualize
visualize: check-config  ## plot the raw ground-based and satellite input data. Usage: make visualize CONFIG=config_ch4.yaml
	pixi run python3 src/local/visualization/AGAGE_insitu.py --config $(CONFIG) --trends --locations --zonal
	pixi run python3 src/local/visualization/NOAA_insitu.py --config $(CONFIG) --trends --locations --zonal
	pixi run python3 src/local/visualization/NOAA_flask.py --config $(CONFIG) --trends --locations --trajectories --zonal
	pixi run python3 src/local/visualization/OBS4MIPs.py --config $(CONFIG) --zonal

.PHONY: collocate
collocate: check-config  ## collocate/pair ground-based and satellite data. Usage: make collocate CONFIG=config_ch4.yaml
	pixi run python3 src/local/processing/pair_selection_AGAGE.py --config $(CONFIG)
	pixi run python3 src/local/processing/pair_selection_NOAA.py --config $(CONFIG)
	pixi run python3 src/local/processing/pair_selection_NOAA_flask.py --config $(CONFIG)

.PHONY: fit
fit: check-config  ## run the configured fits on paired data. Usage: make fit CONFIG=config_ch4.yaml
	pixi run python3 src/local/fits/fit_linear_unc_weight.py --config $(CONFIG)
	pixi run python3 src/local/fits/fit_linear_lat_unc_weight.py --config $(CONFIG)
	pixi run python3 src/local/fits/fit_nonlinear_lat_unc_weight.py --config $(CONFIG)
	pixi run python3 src/local/fits/fit_linear_seasonal_unc_weight.py --config $(CONFIG)
	pixi run python3 src/local/fits/fit_linear_seasonal_lat_unc_weight.py --config $(CONFIG)
	pixi run python3 src/local/fits/fit_ml.py --config $(CONFIG)

.PHONY: scale
scale: check-config  ## scale OBS4MIPs data with each configured fit. Usage: make scale CONFIG=config_ch4.yaml
	pixi run python3 src/local/scaling/scale_satellite_data.py --config $(CONFIG)

.PHONY: report
report: check-config  ## build a PDF report from existing plots. Usage: make report CONFIG=config_ch4.yaml
	pixi run python3 src/local/report/make_report.py --config $(CONFIG)


SCALE ?= false

.PHONY: endtoend
endtoend: check-config  ## Runs all steps: visualize the raw data, collocate the data, run the fits, and generate the report. Usage: make endtoend CONFIG=config_{gas}.yaml [SCALE=true]
	$(MAKE) visualize CONFIG=$(CONFIG)
	$(MAKE) collocate CONFIG=$(CONFIG)
	$(MAKE) fit CONFIG=$(CONFIG)
	@if [ "$(SCALE)" = "true" ]; then $(MAKE) scale CONFIG=$(CONFIG); fi
	$(MAKE) report CONFIG=$(CONFIG)
