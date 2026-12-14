PY        ?= python3
INSTANCE  ?= data/instances/inst_n10.json
ALGO      ?= all
TL        ?= 30
REPLICAS  ?= 5
export PYTHONPATH := $(CURDIR)

.PHONY: install run instances experiments report test clean

install:
	$(PY) -m pip install -r requirements.txt

# Un comando: make run  |  make run INSTANCE=mi.json ALGO=meta
run:
	$(PY) main.py --instance $(INSTANCE) --algo $(ALGO) --time-limit $(TL) --plot

instances:
	$(PY) scripts/generate_instances.py --out data/instances

experiments:
	$(PY) scripts/run_experiments.py --replicas $(REPLICAS) --time-limit $(TL)

report:
	cd report && pdflatex -interaction=nonstopmode memoria.tex && pdflatex -interaction=nonstopmode memoria.tex

test:
	$(PY) -m unittest discover -s tests -v

clean:
	rm -rf results/run __pycache__ */__pycache__ report/*.aux report/*.log report/*.out
