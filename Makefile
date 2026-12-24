PYTHON ?= python
comma := ,
DEFAULT_EVAL_SYSTEMS := rules_original$(comma)rules_guarded$(comma)llm_only$(comma)hybrid_no_policy$(comma)hybrid_no_probability$(comma)hybrid
DEFAULT_REAL_SYSTEMS := llm_only$(comma)hybrid_no_policy$(comma)hybrid_no_probability$(comma)hybrid
DEFAULT_SWEEP_SYSTEMS := rules_original$(comma)rules_guarded$(comma)hybrid
.PHONY: setup gen-data train eval diagnose eval-estimate eval-mock eval-real eval-sweep batch api dashboard test clean index llm-smoke
setup:
	$(PYTHON) -m pip install -r requirements.txt
gen-data:
	$(PYTHON) scripts/generate_sim_data.py --n 2000 --seed 42
train:
	$(PYTHON) scripts/generate_history.py --n 20000 --seed 50000
	$(PYTHON) scripts/train_recovery_model.py --data data/recovery_history_seed_50000_n_20000.csv --seed 50000
eval: eval-mock
diagnose:
	$(PYTHON) -m eval.diagnose_violations --n $(or $(N),500) --seeds $(or $(SEEDS),90001 90002 90003)
eval-estimate:
	$(PYTHON) -m eval.run_eval --estimate --n $(or $(N),2000) --systems $(or $(SYSTEMS),$(DEFAULT_EVAL_SYSTEMS)) --seeds $(or $(SEEDS),90001 90002 90003)
eval-mock:
	LLM_PROVIDER=mock MOCK_LLM_MODE=cooperative-with-tools $(PYTHON) -m eval.run_eval --n $(or $(N),2000) --systems $(or $(SYSTEMS),$(DEFAULT_EVAL_SYSTEMS)) --seeds $(or $(SEEDS),90001 90002 90003) $(if $(MAX_CASES),--max-cases $(MAX_CASES),) $(if $(MAX_COST_USD),--max-cost-usd $(MAX_COST_USD),) --robustness
eval-real:
	$(PYTHON) -m eval.run_eval --real --n $(or $(N),250) --systems $(or $(SYSTEMS),$(DEFAULT_REAL_SYSTEMS)) --seeds $(or $(SEEDS),90001 90002 90003) $(if $(MAX_CASES),--max-cases $(MAX_CASES),) --max-cost-usd $(or $(MAX_COST_USD),10)
eval-sweep:
	LLM_PROVIDER=mock MOCK_LLM_MODE=cooperative-with-tools $(PYTHON) -m eval.sweep_eval --n $(or $(N),500) --systems $(or $(SYSTEMS),$(DEFAULT_SWEEP_SYSTEMS)) --seeds $(or $(SEEDS),90001 90002 90003)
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

