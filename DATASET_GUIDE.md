# Dataset guide - getting REAL Hinglish data

## Honest status
While building this project I tried to download real datasets automatically. **No usable text corpus could be
fetched**, because the public hate-speech releases I checked distribute only **tweet IDs** (Twitter/X rules), not the text:

| What I checked | Result |
|---|---|
| Bohra et al. 2018, GitHub `deepanshu1995/HateSpeech-Hindi-English-Code-Mixed-Social-Media-Text` (4,575 annotated tweets, repo licence GPL-3.0) | Downloaded. Contains `id_annotated.tsv` = tweet IDs + label only. The README says tweet text must be requested from the authors by e-mail. |
| WOAH 2023 `surrey-nlp/woah-aggression-detection` (`cyberbullying_10k.csv`) | Downloaded. Columns are `tweet_id, aggression, offense, codemixed` - no text. |

So the project ships with a **synthetic demo dataset** and is ready for you to plug in a real one.

## Candidate real datasets (verify licence/terms yourself before use)
These are sources I found or know of. I could **not** verify download access or exact licences from this environment.

| Task | Dataset | Where to look |
|---|---|---|
| Hate speech | **HINGHATE** (YouTube + Reddit, ~248k records, TSV, `text` + binary label) | IEEE DataPort: https://ieee-dataport.org/documents/hinghate-one-largest-hinglish-hate-speech-datasets-youtube-and-reddit (may need a free account; read the usage terms) |
| Hate speech | **Indo-HateSpeech** (Hindi-English code-mixed) | Mendeley Data: https://data.mendeley.com/datasets/snc7mxpj6t (check the licence shown on the page) |
| Hate speech | Bohra et al. 2018 paper | https://aclanthology.org/W18-1105/ (text must be requested from authors) |
| Aggression | TRAC-1 Hindi-English corpus (Kumar et al. 2018) | https://arxiv.org/abs/1803.09402 (see the paper for how to obtain the data) |
| Sentiment | **SentiMix / SemEval-2020 Task 9** (Hinglish, positive/negative/neutral) and **SAIL-2017** | Search the task name + "dataset". Files are often in CoNLL format and must be converted to a two-column CSV first. |
| Sentiment | Kaggle "Hinglish sentiment" datasets | Search https://www.kaggle.com/datasets for "hinglish sentiment"; check licence and label meaning on each page. |

Always cite the dataset paper in your report. Do not commit large third-party datasets to GitHub (`data/raw/` is git-ignored).

## How to plug a real dataset into this project
1. Download the file (CSV or TSV) and save it as `data/raw/mydata.csv`.
2. Look at its header. Accepted layouts: `text | sentiment`, `text | label`, `tweet | hate_label`, `tweet | sentiment | hate_label`.
3. Train:
   ```powershell
   python train.py --data data/raw/mydata.csv
   ```
   If column names are unusual:
   ```powershell
   python train.py --data data/raw/mydata.csv --text-col tweet --hate-col task_1 --hate-map "HOF:Hate Speech,NOT:Non-Hate Speech"
   python train.py --data data/raw/sail.csv --text-col sentence --sentiment-col label
   ```
4. **Numeric labels** are never guessed (conventions differ). Tell the loader what they mean:
   `--sentiment-map "0:Negative,1:Neutral,2:Positive"`. For hate, `0/1` is understood as Non-Hate/Hate.
5. **Separate files per task:**
   ```powershell
   python train.py --sentiment-data data/raw/sentiment.csv --hate-data data/raw/hate.csv
   ```
6. Headerless file: add `--no-header` (columns are then called `col0`, `col1`...; pass them with `--text-col col0 --hate-col col1`).
7. Very large file (100k+ rows)? Add `--no-tuning` for a much faster first run.

The training log prints a data report (rows dropped for missing text, duplicates, conflicting labels, unknown labels).
