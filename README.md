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

## Results

To be completed.

## Workflow

One branch per task, then a pull request to `main`. Never commit data, models or embeddings.
