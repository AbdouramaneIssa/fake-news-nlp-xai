# Fake news detection with NLP, audited with XAI

Joint project of the **NLP** and **Explainable AI** courses, PGE4, aivancity.

We build a misinformation classifier of increasing complexity (classical baselines, BiLSTM + GloVe,
DistilBERT), evaluate it rigorously, then audit it with LIME and ELI5 to check whether high scores
reflect real understanding or dataset shortcuts (style, topic, source artifacts).

**Team:** ABDOURAMANE Issa, Ali SIDIBE, Vakaramoko DIOMANDE

**Team guide (in French): [`docs/GUIDE_EQUIPE.md`](docs/GUIDE_EQUIPE.md)** - who does what, conventions, checklists.

## Datasets

| Dataset | Level | Role |
|---|---|---|
| LIAR | short political statements + metadata | main benchmark (6 classes and binary) |
| ISOT or WELFake | full news articles | generalization |

Data is not committed: see [`data/README.md`](data/README.md) for where to put the files.

## Repository layout

```
data/        raw and processed data (git-ignored, see data/README.md)
notebooks/   one notebook per step: exploration, baselines, BiLSTM, transformer, evaluation, XAI
src/         shared code: config, data loading, preprocessing, training
results/     metric tables (CSV)
figures/     plots used in the slides
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

PyTorch is not in `requirements.txt`: install the build that matches your GPU from pytorch.org.

All experiments use a fixed seed (`src/config.py`, `SEED = 42`).

## How to run

Run the notebooks in order. The trained models are not on GitHub: re-create them with notebooks 02 to 04, or put
the shared `models/` folder at the repository root.

| Notebook | Content | Hardware |
|---|---|---|
| `00_download_data` | download LIAR and ISOT into `data/raw/` | any |
| `01_exploration` | class balance, lengths, suspicious artifacts | CPU |
| `02_baselines` | preprocessing ablation, majority, TF-IDF + LogReg / SVM / NB, text vs metadata | CPU |
| `03_bilstm_glove` | BiLSTM + GloVe, frozen vs fine-tuned, 3 seeds | GPU |
| `04_transformer`, `04b_llm_bonus` | DistilBERT (3 seeds, long texts), zero / few-shot LLM | GPU |
| `05_evaluation` | result tables, confusion matrices, cross-dataset test, robustness, error analysis, cost | GPU advised |
| `06a_lime`, `06b_textexplainer` | LIME vs exact explanation, permutation importance, black-box XAI | CPU / GPU |
| `06_xai` | **final XAI notebook**: ELI5 global and local explanations, shortcuts, masking, audit conclusion | CPU |

The saved scikit-learn models need **scikit-learn 1.7.2** (also the version that works with `eli5`).

## Results

Test set, macro-F1 (mean ± std over seeds 42-44 for the neural models).

| Model | LIAR binary | LIAR 6 classes | ISOT | ISOT without source marks |
|---|---|---|---|---|
| Majority class | 0.362 | 0.057 | 0.354 | - |
| TF-IDF + LogReg | 0.627 | 0.244 | 0.992 | 0.987 |
| TF-IDF + linear SVM | **0.631** | 0.247 | 0.996 | 0.991 |
| BiLSTM + GloVe | 0.613 ± 0.005 | 0.245 ± 0.004 | 0.999 ± 0.000 | 0.995 ± 0.001 |
| DistilBERT | 0.630 ± 0.012 | **0.277 ± 0.003** | **1.000 ± 0.000** | **0.997 ± 0.001** |
| LLM qwen2.5 7B, few-shot (300 statements) | 0.531 | - | - | - |

**Main findings**

- **LIAR:** every model plateaus around 0.63. DistilBERT ties with TF-IDF + SVM for about 260 times the training
  time. Metadata alone (speaker, party, state, subject) score as well as the text, and the credit-history counts
  leak the label.
- **ISOT is too easy:** retraining without the Reuters marks costs only 0.3 to 0.5 point, because the shortcuts are
  redundant (typography, image credits, agency style). About 1,000 of the strongest features must be masked before
  the linear model approaches chance.
- **No transfer between datasets:** trained on one dataset and tested on the other, every model falls to chance or
  below (0.50-0.56 from LIAR to ISOT, 0.30-0.32 from ISOT to LIAR, where ISOT models call almost every statement
  fake). Even ISOT titles break the ISOT models (0.30-0.42).
- **Robustness:** typos barely matter (< 1 point). A negation, which flips the meaning, changes only 6-8 % of the
  predictions on LIAR, while a paraphrase, which keeps it, changes 17-23 %: the models react to wording, not meaning.
  On ISOT, removing the punctuation drops DistilBERT from 1.000 to 0.34, and removing the Reuters dateline drops
  the BiLSTM by 68 points.
- **XAI audit:** none of the strongest features of the linear models is about veracity. On LIAR they describe the
  topic and the people (Obama, Obamacare, Wisconsin) and the form of the claim (numbers and comparatives push to
  "true"). On ISOT they describe the publisher (Reuters dateline, "said on Tuesday") and the file formatting.
  LIME, ELI5, TextExplainer and permutation importance all point to the same shortcuts.
- Details, cross-dataset and robustness results: `notebooks/05_evaluation.ipynb` and `notebooks/06_xai.ipynb`.

## Workflow

One branch per task, then a pull request to `main`. Never commit data, models or embeddings.
