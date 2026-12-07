# Build Cyclistic poster-to-project artifacts in this folder.
PYTHON := .venv/bin/python
PIP := $(PYTHON) -m pip

.PHONY: dashboard p2p venv

$(PYTHON):
	python3 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt

venv: $(PYTHON)

dashboard: make_dashboard.py app.py $(PYTHON)
	$(PYTHON) make_dashboard.py

p2p: make_p2p_files.py model.joblib val.csv metrics.csv $(PYTHON)
	$(PYTHON) make_p2p_files.py