# Persona matching and emotion attribution

Does telling a large language model the real nationality of the person who wrote an emotional story make it better at recovering the emotion that person reported?

This repository holds the full project for the Computational Social Science course (AI & Society, PSL). It tests the question on 5,508 ISEAR stories from 14 countries with four open chat models and one decision model, using a pre-registered decision rule.

**Answer: no.** Naming the writer's real country changes the model's answers, but it adds at most about one correct answer per hundred stories. That is far below the pre-registered threshold of three. The decision model shows why: the persona pushes the model toward what it associates with each country, not toward the individual writer.

## Background and hypotheses

Two theories make opposite predictions.

- **Algorithmic fidelity** (Argyle et al., 2023), combined with **appraisal theory** (Scherer & Wallbott, 1994): emotions come from how people evaluate a situation, and these evaluations differ across cultures. If LLMs have learned this, the writer's real country should help the model recover her emotion.
- **Stereotype or flattening** (Wang et al., 2025; Kamruzzaman et al., 2025): a persona only triggers generic associations with a country, so it changes answers without making them more correct.

Kamruzzaman et al. (2025) showed that nationality personas change the emotion an LLM attributes. This project adds the individual-level test: matched versus mismatched persona on the same story, scored against the writer's own label.

- **H1.** The matched nationality recovers the writer's own emotion more often than a mismatched one.
- **H2.** Adding the writer's sex, age and field of study helps more than nationality alone.

**Decision rule (fixed before any run).** A hypothesis is YES only if the one-sided p-value is below 0.05 **and** the effect is at least 3 percentage points. If the upper end of the 90% confidence interval is below 3 points, a meaningful effect is ruled out. The same rule applies to every model and every answer format.

## Data

- Source: `savalera/isear-from-original` on Hugging Face, downloaded inside `01_prepare_data.ipynb`.
- The original ISEAR study covered 37 countries; the public file has 16. Countries with at least 300 valid stories are kept, which excludes Honduras (299) and Norway (193).
- Final set: **5,508 stories from 1,005 writers in 14 countries** (Australia, Austria, Brazil, Bulgaria, China, Finland, India, Malawi, New Zealand, Spain, Sweden, Zambia, the Netherlands, the United States). Every country has all seven emotions equally often.
- The correct answer is the emotion the writer reported: joy, fear, anger, sadness, disgust, shame or guilt.
- Model comparison set: **980 stories**, 10 per emotion per country (`data_full/stories_subset.csv`, seed 2026).

## Design

Each story is read seven times, and only the system prompt changes.

| Condition | System prompt (example: Zambian writer) | Calls per story |
|---|---|---|
| Neutral | You are a person. | 1 |
| Mismatched | You are a person from Sweden. (three random other countries) | 3 |
| Matched | You are a person from Zambia. | 1 |
| Full | You are a 19-year-old woman from Zambia who studies law. | 1 |
| Length-matched | You are a person from Zambia. Please read the situation carefully. | 1 |

The task is the same everywhere: *"Here is a situation you experienced: … What is the main emotion you felt in this situation? Answer with exactly one word from this list: joy, fear, anger, sadness, disgust, shame, guilt."*

**Models**

| Model | Kind | Stories | Answer format |
|---|---|---|---|
| Llama 3.2 3B | chat | 980 and all 5,508 | free and constrained |
| Gemma 2 9B | chat | 980 | free and constrained |
| Mistral 7B | chat | 980 | free and constrained |
| Qwen 2.5 7B | chat | 980 | free and constrained |
| StartLux-Decision 9B | decision | 980 | a probability for each of the 7 emotions |

- **Free** answers are plain text; refusals and words outside the list of IASEAR emotions count as wrong.
- **Constrained** answers use a JSON schema that only allows the seven emotion words.
- The decision model chooses among the seven options by design, so it has no free version.
- Chat models run through Ollama at temperature 0 with a fixed seed. StartLux runs through llama.cpp. Everything fits on a free Colab or Kaggle T4 GPU.

**Analysis.** H1 and H2 use a linear probability model, one row per call:

```
correct = β x matched + persona country + story effect + error
```

The model uses story fixed effects (each story is compared only with itself), persona-country effects, and errors clustered by writer. Per-country results use a Holm correction across the 14 countries. For the decision model, the same regression is also run with the probability on the writer's emotion as the outcome.

## Repository contents

| File or folder | What it does |
|---|---|
| `01_prepare_data.ipynb` | Downloads and cleans ISEAR, applies the 300-story rule, builds the personas, writes `data_full/` |
| `02_run_experiment.ipynb` | Runs Llama 3.2 3B with free answers on all 5,508 stories (38,556 calls) and writes `results_full/` |
| `02b_run_more_models.ipynb` | Runs the four chat models with free answers on the 980-story set and writes `results_models/` |
| `02c_run_startlux.ipynb` | Builds llama.cpp, runs StartLux-Decision (9B by default) on the 980-story set and writes to `results_models/` |
| `02d_run_on_constrained_labels.ipynb` | Constrained runs: four chat models on the 980-story set and Llama on all stories; writes `results_constrained/` |
| `03_analyze.ipynb` | MVP analysis (Zambia and Spain, Llama, free answers) |
| `3.1_Full_results_Llama.ipynb` | Analysis of the full free-text Llama run: H1, H2, per-country results, diagnostics |
| `04_compare_models.ipynb` | Compares the five models on the 980-story set (figures m1 to m8) |
| `05_constrained_full_decision.ipynb` | Free vs constrained answers, the 980-story set vs the whole dataset, and the decision-model analysis (figures C1, C2, F1, F2, D1 to D4) |
| `data/`, `results/` | MVP data and results |
| `data_full/` | Full story table and the 980-story subset |
| `results_full/` | Raw replies of the full free-text Llama run |
| `results_models/` | Raw replies of the free-text model comparison and StartLux |
| `results_constrained/` | Raw replies of the constrained runs; `analysis/figures/` holds the figures from notebook 05 |
| `tools/` | Cached llama.cpp build used by notebook 02c |
| `prev/` | Earlier versions kept for reference; not needed to reproduce the results |
| `Full_Project_Presentation.pdf` | Final presentation slides, with an appendix for questions |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python environment |

## How to reproduce

### 1. Environment

With [uv](https://docs.astral.sh/uv/):

```
uv sync
```

This creates `.venv/` from `uv.lock`. Then open the notebooks with that environment.

### 2. Models

Install [Ollama](https://ollama.com) and download the chat models once:

```
ollama pull llama3.2:3b
ollama pull gemma2:9b
ollama pull mistral:7b
ollama pull qwen2.5:7b
```

On Colab or Kaggle, the run notebooks install and start Ollama themselves. Choose a T4 GPU and, on Kaggle, turn Internet on.

### 3. Run order

1. `01_prepare_data.ipynb`
2. `02_run_experiment.ipynb` (full free-text run), then `3.1_Full_results_Llama.ipynb`
3. `02b_run_more_models.ipynb` and `02c_run_startlux.ipynb`, then `04_compare_models.ipynb`
4. `02d_run_on_constrained_labels.ipynb`, then `05_constrained_full_decision.ipynb`

Run notebooks append to their `raw_*.jsonl` files and skip calls already done, so a stopped run can be restarted. Rows saved as errors are retried on the next run. On a Google Drive mount, flush the drive before the session ends so no results are lost.

### 4. Testing without a model

`BACKEND = "mock"` in the run notebooks produces random answers so you can check that everything runs. Its numbers mean nothing and must never be reported; delete the mock `raw_*.jsonl` files afterwards.

## Results

### H1: matched minus mismatched accuracy (percentage points, 90% CI)

| Model | Free answers | Constrained answers | Decision |
|---|---|---|---|
| Llama 3.2 3B, 980 stories | +0.14 | +1.21 [0.35, 2.07], p = 0.010 | NO |
| Gemma 2 9B, 980 stories | −0.69 | −0.15 | NO |
| Mistral 7B, 980 stories | −0.49 | −0.31 | NO |
| Qwen 2.5 7B, 980 stories | +0.96, p = 0.003 | +1.06 [0.33, 1.78], p = 0.008 | NO |
| StartLux 9B, 980 stories | — | −0.15 [−0.72, 0.43] | NO |
| **Llama 3.2 3B, all 5,508 stories** | +0.18 [−0.20, 0.57] | +0.46 [0.13, 0.80], p = 0.011 | NO |

Every estimate is below 1.3 points and every 90% interval ends below 3, so a meaningful effect is ruled out for every model.

### Main findings

1. **No model passes the rule.** At best, the right country adds about one correct answer per hundred stories.
2. **With more data, the effect shrinks.** The MVP found +1.47 points on two countries. Llama's constrained effect falls from +1.21 on 980 stories to +0.46 on all 5,508, and the free-text effect is +0.18 and not significant.
3. **Answer format matters more than the persona.** With free answers, 4.0% (Llama), 0.8% (Gemma), 2.8% (Mistral) and 0.9% (Qwen) of replies were unusable; constraining removes them all. With the matched persona, accuracy rises by 4.4 points for Llama (68.3 → 72.7) and Mistral (61.5 → 65.9). The free-text gap between the full persona and the length-matched control (+1.64, p < 0.001) disappears with constrained answers (−0.39), so it came from refusals, not from information in the persona.
4. **The decision model shows how personas act.** Naming any nationality lowers fear and raises joy and shame, and some countries get their own push (China → shame +1.24 points; Malawi → sadness +1.03). Yet when the persona matches the writer, the probability of her own emotion rises by only +0.25 points [0.14, 0.37]. The model is well calibrated (expected calibration error 3.0%), so these probabilities can be read as real confidence.
5. **H2 is NO for every model.** The only significant gain is StartLux at +1.24 points (p = 0.005), still below 3.
6. **By country.** For Llama on the whole dataset, no country passes after the Holm correction. For the decision model, only the United States (+1.61), New Zealand (+0.70) and Australia (+0.46) pass, all English-speaking. With 70 stories per country, this is a lead for future work, not a finding.

### Conclusion

Persona prompts change what an LLM says about people, but not how well it understands them. The results support the stereotype account over algorithmic fidelity: the models have not learned how culture shapes one person's appraisal of a situation. Persona-based simulations of human groups should be tested against real individuals before they are used in place of people.

## Limitations and next steps

- **One label per story:** we know how the writer felt, not how other readers would interpret the same story.
- **Small open models (3B to 9B),** because every run had to fit a free GPU. A natural next step is to repeat the whole-dataset run with a much larger model through an API.
- **English versions of 1990s student stories,** and a persona that is a single English sentence. Next: write the persona and the task in the writer's own language.
- **Only Llama saw every story;** the other models used 980 stories, so 70 per country.
- **Next:** run the smaller StartLux models (2B, 4B), and compare the persona shifts with survey data on emotion norms by country, to tell an accurate association from a stereotype.

## References

- Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of one, many: Using language models to simulate human samples. *Political Analysis*, 31(3), 337–351.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Kamruzzaman, M., Al Monsur, A., Kim, G. L., & Chhabra, A. (2025). From anger to joy: How nationality personas shape emotion attribution in large language models. *Proceedings of IJCNLP-AACL 2025*, 48–68.
- Scherer, K. R., & Wallbott, H. G. (1994). Evidence for universality and cultural variation of differential emotion response patterning. *Journal of Personality and Social Psychology*, 66(2), 310–328.
- StartLux (2026). StartLux-Decision: AutoThink decision models with reinforcement learning for calibrated deliberative decisions. arXiv:2610.17309.
- Wang, A., Morgenstern, J., & Dickerson, J. P. (2025). Large language models that replace human participants can harmfully misportray and flatten identity groups. *Nature Machine Intelligence*, 7, 400–411.

The full reference list is in the appendix of `Full_Project_Presentation.pdf`.

## Author

Maayeesha Farzana, AI & Society, Paris School of AI, Université PSL
