# CodeLens: An Explainable AI Lens for Developer Burnout via GitHub Behaviour

Core method: **PCDS (Personalised Circadian Deviation Score)**. See `THEOREMS.md` for the formal properties.

```
git clone -> extract (anonymise) -> daily features -> personal robust z-scores -> weighted logit B
          -> EWMA S  (+ Isolation-Forest A) -> risk R = a*S + (1-a)*A -> exact Shapley reasons -> dashboard
```

## Setup
```bash
pip install -r requirements.txt           # vaderSentiment / shap / transformers are optional
python -m unittest tests.test_codelens    # 8 tests: theorems, Hinglish NLP, git extraction
streamlit run app.py                      # dashboard on the bundled SYNTHETIC sample
python run_demo.py                        # synthetic experiment + figure (~3-4 min)
```

## Run on REAL data (what your paper needs)
1. Fill `survey/volunteers_template.csv` (consenting people only) -> collect CBI/PSS scores -> `survey/survey_scores.csv`.
2. Clone each volunteer's repos locally, then:
   `python -m codelens.cli extract path/to/repo1 path/to/repo2 --volunteers survey/volunteers.csv --scrub -o data/commits.csv`
3. `python -m codelens.cli evaluate data/commits.csv survey/survey_scores.csv`
   prints method comparison, ablation, leave-one-out validation and learned weights (-> `results/learned_weights.json`).
4. `python -m codelens.cli score data/commits.csv --weights results/learned_weights.json -o results/scores.csv`
5. `streamlit run app.py` -> upload `data/commits.csv`.

## Honesty notes (put these in your paper's Limitations)
* Synthetic results (`results/`) are a sanity check ONLY. Never present them as real-world evidence.
* The score is a correlational well-being indicator, not a diagnosis. Commit behaviour is an indirect signal.
* Hinglish handling is lexicon-based (romanised Hinglish). Devanagari script is not handled; a transformer is optional via `CODELENS_HF_MODEL`.
* Isolation Forest is fit retrospectively per developer (offline analysis); an online deployment would need a rolling fit.
* Thresholds in `risk_level()` (0.40 / 0.60) are descriptive; calibrate on your survey data.
