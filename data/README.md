# Data (not committed)

Run `notebooks/00_download_data.ipynb` once: it downloads LIAR and ISOT into `data/raw/` and checks them.
Everything in `data/` except this README is git-ignored.

```
data/raw/liar/      train.tsv  valid.tsv  test.tsv
data/raw/isot/      True.csv   Fake.csv          (or data/raw/welfake/WELFake_Dataset.csv)
data/processed/     cleaned / split versions produced by the notebooks
```

Use the official LIAR train/valid/test split. For the article-level dataset there is no official
split: deduplicate first, then split with a fixed seed (see notebooks/01_exploration).
