"""Load LIAR and ISOT with the same labels and splits for the whole team.

    from src.data import load_liar, load_isot

Run `python -m src.data` from the repository root to print the split sizes and check for leaks.
"""
import csv

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, DATA_RAW, SEED

# Credit history counts include the current statement (see the LIAR README): they leak the label.
LIAR_HISTORY = ["barely_true_counts", "false_counts", "half_true_counts",
                "mostly_true_counts", "pants_on_fire_counts"]
LIAR_COLUMNS = ["id", "label", "statement", "subject", "speaker", "job_title", "state", "party",
                *LIAR_HISTORY, "context"]

# Ordered from least to most truthful: the position is the 6-class label.
LIAR_LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LIAR_SPLITS = ("train", "valid", "test")

ISOT_SPLIT_FILE = DATA_PROCESSED / "isot_split.csv"


def normalize_text(text: pd.Series) -> pd.Series:
    """Lowercase and collapse whitespace. Used only to compare texts, not to train on."""
    return text.str.lower().str.split().str.join(" ")


def load_liar(split: str = "train", binary: bool = False) -> pd.DataFrame:
    """Return one official LIAR split ("train", "valid" or "test").

    label: 0 = pants-fire ... 5 = true, or with binary=True,
           0 = fake (pants-fire, false, barely-true) and 1 = real (half-true, mostly-true, true).
    """
    if split not in LIAR_SPLITS:
        raise ValueError(f"split must be one of {LIAR_SPLITS}, got {split!r}")

    # QUOTE_NONE: some statements contain unclosed quotes. Without it, pandas silently merges
    # several rows into one (10,240 train rows instead of the real 10,269).
    df = pd.read_csv(DATA_RAW / "liar" / f"{split}.tsv", sep="\t", header=None,
                     names=LIAR_COLUMNS, quoting=csv.QUOTE_NONE, encoding="utf-8",
                     dtype={"id": str, "label": str})

    codes = {name: i for i, name in enumerate(LIAR_LABELS)}
    unknown = set(df["label"]) - set(codes)
    if unknown:
        raise ValueError(f"Unknown LIAR labels: {unknown}")
    df["label"] = df["label"].map(codes).astype(int)
    if binary:
        df["label"] = (df["label"] >= codes["half-true"]).astype(int)
    return df


def _read_isot_clean() -> pd.DataFrame:
    """Read both ISOT files, then drop empty and duplicated texts (before any split)."""
    real = pd.read_csv(DATA_RAW / "isot" / "True.csv").assign(label=1)
    fake = pd.read_csv(DATA_RAW / "isot" / "Fake.csv").assign(label=0)
    df = pd.concat([real, fake], ignore_index=True)
    df.insert(0, "id", df.index)  # position in True.csv + Fake.csv: stable across machines

    key = normalize_text(df["text"].fillna(""))
    # Same text means same article even if the title differs, so this also covers title + text.
    return df[(key != "") & ~key.duplicated()].reset_index(drop=True)


def _make_isot_split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified 70 / 15 / 15 split. Returns the columns id and split."""
    train, rest = train_test_split(df[["id", "label"]], test_size=0.30,
                                   stratify=df["label"], random_state=SEED)
    valid, test = train_test_split(rest, test_size=0.50,
                                   stratify=rest["label"], random_state=SEED)
    parts = [part[["id"]].assign(split=name)
             for name, part in (("train", train), ("valid", valid), ("test", test))]
    return pd.concat(parts).sort_values("id", ignore_index=True)


def load_isot() -> pd.DataFrame:
    """Return ISOT: id, title, text, subject, date, label (0 = fake, 1 = real), split.

    The split is created once, then reused from data/processed/isot_split.csv.
    Do not use `subject` as a feature: its values differ between real and fake articles.
    """
    df = _read_isot_clean()
    if ISOT_SPLIT_FILE.exists():
        split = pd.read_csv(ISOT_SPLIT_FILE)
    else:
        split = _make_isot_split(df)
        ISOT_SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(ISOT_SPLIT_FILE, index=False)

    if set(split["id"]) != set(df["id"]):
        raise ValueError(f"{ISOT_SPLIT_FILE} does not match the raw ISOT files: "
                         "delete it and call load_isot() again.")
    return df.merge(split, on="id", validate="one_to_one")


def _overlap(a: pd.Series, b: pd.Series) -> int:
    """Number of distinct normalized texts present in both series."""
    return len(set(normalize_text(a)) & set(normalize_text(b)))


def main() -> None:
    liar = {s: load_liar(s) for s in LIAR_SPLITS}
    print("LIAR (official split)")
    for name, df in liar.items():
        real = load_liar(name, binary=True)["label"].mean()
        print(f"  {name:5s} {len(df):6d} rows | 6 classes: "
              f"{df['label'].value_counts().sort_index().tolist()} | binary real: {real:.1%}")
    for name in ("valid", "test"):
        n = _overlap(liar["train"]["statement"], liar[name]["statement"])
        print(f"  statements shared by train and {name}: {n}")

    isot = load_isot()
    parts = {s: isot[isot["split"] == s] for s in LIAR_SPLITS}
    print("\nISOT (deduplicated, then split)")
    for name, df in parts.items():
        print(f"  {name:5s} {len(df):6d} rows | real: {df['label'].mean():.1%}")
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        n = _overlap(parts[a]["text"], parts[b]["text"])
        print(f"  texts shared by {a} and {b}: {n}")
        if n:
            raise AssertionError("ISOT leak between splits")


if __name__ == "__main__":
    main()
