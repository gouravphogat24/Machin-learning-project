# Hinglish AI Analyzer
**Low-Resource Hinglish Sentiment Analysis and Hate Speech Detection Using Machine Learning**

A complete, explainable, classical-ML project. It reads Hinglish (Hindi in Roman letters, English, or mixed) and predicts
1. **Sentiment**: Positive / Negative / Neutral
2. **Hate speech**: Hate Speech / Non-Hate Speech

> **Important - data honesty.** This repository ships with a **synthetic demo dataset** (about 200 hand-written sentences) so it runs
> anywhere. It is *not* a research dataset, and metrics measured on it are *not* scientific results. See [DATASET_GUIDE.md](DATASET_GUIDE.md)
> for real datasets and how to plug them in with one command.

## Problem statement
Social-media text in India is full of code-mixing, creative spelling (*acha/accha/achha*), slang and emojis. Standard English tools fail on it,
and labelled Hinglish data is scarce ("low-resource"). We build and compare simple, understandable models for it.

## Objectives
- Preprocess Hinglish carefully without destroying meaning (keep negations, keep Hindi words).
- Compare Logistic Regression, Linear SVM and Naive Bayes on word, character and combined TF-IDF features.
- Evaluate honestly (stratified split, cross-validation, no leakage, macro-F1, confusion matrices).
- Explain predictions using real model weights; discuss bias and false positives/negatives for the hate-speech task.
- Provide a professional Streamlit app that loads saved models (no retraining at start-up).

## Features
- One-command training: `python train.py` (9 experiments per task, CSV metrics, plots, saved models)
- Flexible dataset loader: custom column names, label spellings, missing values, duplicates, conflicting labels, imbalance report
- Streamlit dashboard: Home, Text Analyzer, Model Comparison, Dataset Explorer (with CSV upload), About
- Explainability: per-prediction word contributions and global top features
- 67 automated pytest tests (preprocessing, loading, training, prediction, invalid input, app pages)
- Exploration notebook, viva Q&A, dataset guide

## Technology stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib, pytest, Git. No deep learning, no paid APIs. (NLTK was not needed.)

## ML algorithms
| Component | Choice |
|---|---|
| Features | TF-IDF word 1-2 grams; TF-IDF character 2-5 grams (`char_wb`); both combined |
| Models | Logistic Regression, Linear SVM (`LinearSVC`), Multinomial Naive Bayes |
| Imbalance | `class_weight="balanced"` (equal priors for Naive Bayes) |
| Selection | 5-fold stratified CV macro-F1 + small grid search on the **training split only**; test set only for reporting |

## Project structure
```
hinglish_ai_analyzer/
├── app.py                    # Streamlit entry point (navigation)
├── train.py                  # one-command training
├── requirements.txt  README.md  DATASET_GUIDE.md  VIVA_QUESTIONS.md  .gitignore
├── pages/                    # Home, Text Analyzer, Model Comparison, Dataset Explorer, About
├── src/
│   ├── config.py             # paths, labels, column-name synonyms
│   ├── preprocessing.py      # Hinglish cleaning (documented step by step)
│   ├── data_loader.py        # load / validate / clean datasets
│   ├── modeling.py           # pipelines, cross-validation, model selection
│   ├── train_sentiment.py    # Task A
│   ├── train_hate_speech.py  # Task B
│   ├── evaluation.py         # metrics + plots
│   ├── explainability.py     # coefficient-based explanations
│   ├── predict.py            # loads saved models, predicts
│   ├── sample_data.py        # SYNTHETIC demo data generator
│   └── ui.py                 # Streamlit helpers
├── data/{raw,processed,sample}/
├── models/                   # saved .joblib models + training_summary.json
├── results/{metrics,plots}/  # CSV metrics and PNG charts
├── notebooks/exploratory_analysis.ipynb
└── tests/
```

## Installation (Windows 11, PowerShell, VS Code)
Open the project folder in VS Code, then **Terminal > New Terminal** (PowerShell):
```powershell
python --version                      # needs Python 3.9 or newer
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
streamlit run app.py
```
Your browser opens at http://localhost:8501. In VS Code, pick the interpreter `venv\Scripts\python.exe` (Ctrl+Shift+P > *Python: Select Interpreter*).

### Common Windows problems
| Problem | Fix |
|---|---|
| `venv\Scripts\activate` says *running scripts is disabled* | Run once: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again. Or use `venv\Scripts\activate.bat` in Command Prompt. |
| `python` is not recognised | Install Python from python.org and tick **Add python.exe to PATH**; or try `py -m venv venv`. |
| `streamlit` is not recognised | The venv is not active (no `(venv)` in the prompt). Activate it, or run `python -m streamlit run app.py`. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| `pip install` SSL / network errors | Check internet/proxy; retry `pip install -r requirements.txt --default-timeout=100`. |
| App says *No trained models found* | Run `python train.py` first. |
| Garbled Hindi/emoji in the console | `chcp 65001` (UTF-8) before running Python. |

## Training
```powershell
python train.py                       # uses a CSV in data\raw\ if present, otherwise the synthetic demo data
python train.py --demo                # force the demo data
python train.py --data data\raw\mydata.csv --text-col tweet --hate-col hate_label
python train.py --no-tuning           # faster
```
Outputs: `models\*.joblib`, `results\metrics\*.csv`, `results\plots\*.png`, `data\processed\training_data.csv`.

## Testing
```powershell
python -m pytest -q
```

## Dataset setup
Read [DATASET_GUIDE.md](DATASET_GUIDE.md). Short version: save a CSV/TSV in `data\raw\` and run `python train.py --data data\raw\yourfile.csv`.
The loader accepts `text|sentiment`, `text|label`, `tweet|hate_label`, `tweet|sentiment|hate_label`.

## Results (SYNTHETIC demo data - illustrative only)
Produced by `python train.py --demo` on 204 hand-written rows (163 train / 41 test, seed 42). The test set is tiny
(only 8 hate examples), so these numbers are **noisy and optimistic**: the demo sentences share a lot of vocabulary.
Your numbers on real data will be lower and more meaningful. Models below were selected by cross-validation, not by test score.

**Sentiment (3 classes)**

| Model | Features | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Logistic Regression | char | 0.818 | 0.878 | 0.877 |
| **Linear SVM (selected best by CV)** | word+char | 0.842 | 0.829 | 0.830 |
| Naive Bayes | word+char | 0.799 | 0.854 | 0.850 |

**Hate speech (2 classes)**

| Model | Features | CV macro-F1 | Test accuracy | Test macro-F1 | Hate precision | Hate recall |
|---|---|---|---|---|---|---|
| Linear SVM | word | 0.938 | 0.951 | 0.929 | 0.800 | 1.000 |
| **Logistic Regression (selected best by CV)** | word+char | 0.939 | 0.976 | 0.963 | 0.889 | 1.000 |
| Naive Bayes | word+char | 0.936 | 0.927 | 0.897 | 0.727 | 1.000 |

Note that the differences between models are within noise for a 41-row test set. Re-run `python train.py` and the numbers
in `results/metrics/` will be regenerated from whatever data you train on. Charts are in `results/plots/`.

## Screenshots
Add your own after running the app (Windows: **Win+Shift+S**), save them in a `screenshots/` folder and link them here:
```
![Home](screenshots/home.png)
![Text Analyzer](screenshots/analyzer.png)
![Model Comparison](screenshots/comparison.png)
```

## Limitations
- Tiny/synthetic data by default; real datasets are needed for real conclusions.
- Bag-of-n-grams cannot understand sarcasm, long context, or irony.
- Slang dictionary covers only common words; no transliteration or word-level language identification.
- Hate-speech labels are subjective and datasets can be biased; false positives and false negatives are both harmful.
- Linear SVM has no probabilities (the app shows a margin); Naive Bayes probabilities are over-confident.

## Future scope
Real large datasets (e.g. HINGHATE), multilingual transformers (MuRIL, XLM-R), transliteration, language identification, probability
calibration, bias audits, human-in-the-loop review.

## References
- Bohra et al. (2018), *A Dataset of Hindi-English Code-Mixed Social Media Text for Hate Speech Detection*, PEOPLES Workshop. https://aclanthology.org/W18-1105/
- Kumar et al. (2018), *Aggression-annotated Corpus of Hindi-English Code-mixed Data*. https://arxiv.org/abs/1803.09402
- HINGHATE dataset, IEEE DataPort. https://ieee-dataport.org/documents/hinghate-one-largest-hinglish-hate-speech-datasets-youtube-and-reddit
- Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12.
