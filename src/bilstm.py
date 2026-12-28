"""BiLSTM + GloVe text classifier (task A4), shared by notebook 03 and the XAI notebook.

    from src.bilstm import tokenize, build_vocab, embedding_matrix, encode, train_model, predict_proba
    from src.bilstm import BiLSTMPredictor          # texts -> probabilities, for LIME / ELI5

Choices (justified in notebooks/03_bilstm_glove.ipynb):
  * same cleaning as the baselines (src.preprocess: lowercase + URLs removed), then a GloVe-style tokenizer;
  * vocabulary built on the training set only;
  * index 0 = padding, index 1 = <unk>;
  * training words missing from GloVe get a random vector if they appear at least twice, otherwise <unk>.
"""
import copy
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.config import set_seed
from src.preprocess import preprocess

PAD, UNK = 0, 1

# GloVe (Wikipedia + Gigaword) was built with the Stanford tokenizer: "don't" -> "do" + "n't", "it's" -> "it" + "'s".
_NT = re.compile(r"n't\b")
_TOKEN = re.compile(r"n't|'[a-z]+|[a-z0-9]+|[^\w\s]")


def tokenize(text: str, strip_source: bool = False) -> list:
    """Clean like the baselines, then split into GloVe-style tokens (punctuation kept as tokens)."""
    text = preprocess(text, strip_source=strip_source)
    return _TOKEN.findall(_NT.sub(" n't", text))


def build_vocab(token_lists, glove_index, min_freq_oov: int = 2) -> dict:
    """Training-set vocabulary: every word known by GloVe, plus unknown words seen at least `min_freq_oov` times."""
    counts = Counter(t for tokens in token_lists for t in tokens)
    words = sorted(w for w, c in counts.items() if w in glove_index or c >= min_freq_oov)
    return {w: i for i, w in enumerate(["<pad>", "<unk>", *words])}


def embedding_matrix(vocab: dict, kv, seed: int = 42):
    """GloVe vectors for known words; random vectors with GloVe's spread for the others; zeros for padding.

    kv: gensim KeyedVectors (needs .key_to_index, .vectors, .vector_size).
    Returns (matrix, number of words found in GloVe).
    """
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, float(kv.vectors.std()), (len(vocab), kv.vector_size)).astype(np.float32)
    matrix[PAD] = 0.0
    found = 0
    for word, i in vocab.items():
        j = kv.key_to_index.get(word)
        if j is not None:
            matrix[i] = kv.vectors[j]
            found += 1
    return matrix, found


def encode(token_lists, vocab: dict, max_len: int):
    """Token lists -> (ids [n, max_len], lengths [n]). Keeps the first `max_len` tokens; an empty text becomes <unk>."""
    ids = np.zeros((len(token_lists), max_len), dtype=np.int64)
    lengths = np.zeros(len(token_lists), dtype=np.int64)
    for r, tokens in enumerate(token_lists):
        row = [vocab.get(t, UNK) for t in tokens[:max_len]] or [UNK]
        ids[r, :len(row)] = row
        lengths[r] = len(row)
    return torch.from_numpy(ids), torch.from_numpy(lengths)


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> [last forward state, last backward state, max-pool over time] -> linear."""

    def __init__(self, embeddings, n_classes: int, hidden: int = 128, layers: int = 1,
                 dropout: float = 0.3, freeze: bool = True):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.as_tensor(embeddings), freeze=freeze, padding_idx=PAD)
        self.lstm = nn.LSTM(self.embedding.embedding_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_classes)

    def forward(self, ids, lengths):
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, (h, _) = self.lstm(packed)
        states, _ = pad_packed_sequence(states, batch_first=True, padding_value=float("-inf"))
        pooled = states.max(dim=1).values                     # padding is -inf, so it is never the max
        last = torch.cat([h[-2], h[-1]], dim=1)               # last layer, forward and backward
        return self.out(self.dropout(torch.cat([last, pooled], dim=1)))


def count_params(model) -> tuple:
    """(all parameters, trainable parameters)."""
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def predict_proba(model, ids, lengths, device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        l = lengths[i:i + batch_size]
        x = ids[i:i + batch_size, :int(l.max())]              # drop the padding columns this batch does not need
        out.append(torch.softmax(model(x.to(device), l), dim=1).float().cpu())
    return torch.cat(out).numpy()


def train_model(train, valid, embeddings, n_classes: int, freeze: bool, seed: int, device,
                hidden: int = 128, dropout: float = 0.3, lr: float = 1e-3, batch_size: int = 64,
                max_epochs: int = 20, patience: int = 3, class_weights=None, verbose: bool = True):
    """Adam + early stopping on validation macro-F1. Returns (best model, history, training time in s).

    train, valid: (ids, lengths, labels) tensors from `encode`.
    """
    set_seed(seed)
    model = BiLSTMClassifier(embeddings, n_classes, hidden=hidden, dropout=dropout, freeze=freeze).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    weight = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    generator = torch.Generator().manual_seed(seed)

    ids, lengths, labels = train
    v_ids, v_lengths, v_labels = valid
    v_true = v_labels.numpy()
    best_f1, best_state, wait, history = -1.0, None, 0, []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            l = lengths[idx]
            x = ids[idx, :int(l.max())]
            loss = loss_fn(model(x.to(device), l), labels[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)

        proba = predict_proba(model, v_ids, v_lengths, device)
        val_loss = float(-np.log(proba[np.arange(len(v_true)), v_true] + 1e-12).mean())
        val_f1 = f1_score(v_true, proba.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": total / len(labels), "val_loss": val_loss, "val_macro_f1": val_f1})
        if verbose:
            print(f"    epoch {epoch:2d} | train loss {total / len(labels):.4f} | val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_state, wait = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, time.perf_counter() - start


def balanced_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Same formula as sklearn's class_weight="balanced": n / (k * count)."""
    counts = np.bincount(labels, minlength=n_classes)
    return len(labels) / (n_classes * np.maximum(counts, 1))


class BiLSTMPredictor:
    """Raw texts -> class probabilities. This is the function LIME / ELI5 TextExplainer need."""

    def __init__(self, model, vocab: dict, max_len: int, strip_source: bool = False, device="cpu"):
        self.model, self.vocab, self.max_len = model.to(device).eval(), vocab, max_len
        self.strip_source, self.device = strip_source, device

    def predict_proba(self, texts) -> np.ndarray:
        tokens = [tokenize(t, self.strip_source) for t in texts]
        ids, lengths = encode(tokens, self.vocab, self.max_len)
        return predict_proba(self.model, ids, lengths, self.device)

    def save(self, path) -> None:
        m = self.model
        torch.save({"state_dict": m.state_dict(), "vocab": self.vocab, "max_len": self.max_len,
                    "strip_source": self.strip_source, "n_classes": m.out.out_features,
                    "hidden": m.lstm.hidden_size, "freeze": not m.embedding.weight.requires_grad}, path)

    @classmethod
    def load(cls, path, device="cpu") -> "BiLSTMPredictor":
        ckpt = torch.load(path, map_location="cpu")
        dim = ckpt["state_dict"]["embedding.weight"].shape
        model = BiLSTMClassifier(np.zeros(dim, dtype=np.float32), ckpt["n_classes"], hidden=ckpt["hidden"],
                                 freeze=ckpt["freeze"])
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["vocab"], ckpt["max_len"], ckpt["strip_source"], device)
