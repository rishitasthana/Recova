PYTHON ?= python
.PHONY: setup gen-data train eval batch api dashboard test clean index llm-smoke
setup:
	$(PYTHON) -m pip install -r requirements.txt
gen-data:
	$(PYTHON) scripts/generate_sim_data.py --n 2000 --seed 42
train:
	$(PYTHON) -m recova.train_model
eval:
	$(PYTHON) eval/run_eval.py --n 2000
batch:
	$(PYTHON) scripts/batch_runner.py
api:
	$(PYTHON) -m uvicorn api.main:app --reload
dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py
test:
	$(PYTHON) -m pytest -q
index:
	$(PYTHON) scripts/build_policy_index.py
llm-smoke:
	$(PYTHON) scripts/llm_smoke_test.py
clean:
	$(PYTHON) -c "from pathlib import Path; Path('data/recova.db').unlink(missing_ok=True)"
