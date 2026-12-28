"""DistilBERT fine-tuning (task A5), shared by notebook 04 and the XAI notebook.

    from src.transformer import tokenize_texts, truncate, train_model, predict_proba, DistilBERTPredictor

Choices (justified in notebooks/04_transformer.ipynb):
  * same cleaning as the rest of the project (src.preprocess), then the DistilBERT WordPiece tokenizer;
  * long texts: keep the beginning ("head") or the beginning + the end ("head_tail", Sun et al., 2019);
  * AdamW + linear warmup / decay, bf16 mixed precision on GPU, early stopping on validation macro-F1.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

from src.config import set_seed
from src.preprocess import preprocess

MODEL_NAME = "distilbert-base-uncased"
hf_logging.set_verbosity_error()        # hides "some weights are newly initialized" (expected: new classification head)
hf_logging.disable_progress_bar()


def tokenize_texts(tokenizer, texts, strip_source: bool = False, chunk: int = 2000) -> list:
    """Clean like the baselines, then WordPiece ids WITHOUT special tokens and WITHOUT truncation (int32 arrays)."""
    out = []
    texts = list(texts)
    for i in range(0, len(texts), chunk):
        clean = [preprocess(t, strip_source=strip_source) for t in texts[i:i + chunk]]
        ids = tokenizer(clean, add_special_tokens=False, truncation=False)["input_ids"]
        out.extend(np.asarray(x, dtype=np.int32) for x in ids)
    return out


def truncate(ids: np.ndarray, max_len: int, strategy: str, cls_id: int, sep_id: int, head: int = 128) -> np.ndarray:
    """Fit a text into `max_len` tokens, [CLS] and [SEP] included.

    head      : the first max_len - 2 word pieces;
    head_tail : the first `head` word pieces + the last ones (Sun et al., 2019, "How to fine-tune BERT for text
                classification?": the end of a news article often carries its conclusion).
    """
    room = max_len - 2
    if len(ids) > room:
        if strategy == "head":
            ids = ids[:room]
        elif strategy == "head_tail":
            ids = np.concatenate([ids[:head], ids[len(ids) - (room - head):]])
        else:
            raise ValueError(strategy)
    return np.concatenate([[cls_id], ids, [sep_id]]).astype(np.int64)


def _pad(seqs, pad_id: int):
    length = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.from_numpy(s)
        mask[r, :len(s)] = 1
    return ids, mask


def _autocast(device):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)


@torch.no_grad()
def predict_proba(model, seqs, pad_id: int, device, batch_size: int = 64) -> np.ndarray:
    """Class probabilities. Texts are sorted by length so that each batch carries little padding."""
    model.eval()
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.zeros((len(seqs), model.config.num_labels), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        ids, mask = _pad([seqs[j] for j in idx], pad_id)
        with _autocast(device):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


def train_model(train_seqs, train_labels, val_seqs, val_labels, n_classes: int, seed: int, device,
                model_name: str = MODEL_NAME, pad_id: int = 0, lr: float = 2e-5, batch_size: int = 16,
                grad_accum: int = 1, max_epochs: int = 4, patience: int = 2, warmup: float = 0.1,
                weight_decay: float = 0.01, class_weights=None, verbose: bool = True):
    """Fine-tune a pretrained encoder. Returns (best model, history, training time in s).

    Effective batch = batch_size * grad_accum. The learning rate rises linearly during the first `warmup` share of
    the steps, then decreases linearly to 0 at the end of `max_epochs`.
    """
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes).to(device)
    no_decay = ("bias", "LayerNorm", "layer_norm")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    steps_per_epoch = math.ceil(len(train_seqs) / (batch_size * grad_accum))
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = max(1, int(warmup * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup_steps if s < warmup_steps
        else max(0.0, (total_steps - s) / max(1, total_steps - warmup_steps)))
    weight = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    rng = np.random.default_rng(seed)
    labels = torch.tensor(np.array(train_labels), dtype=torch.long)
    v_true = np.asarray(val_labels)

    best_f1, best_state, wait, history = -1.0, None, 0, []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(train_seqs))
        n_batches = math.ceil(len(order) / batch_size)
        running = 0.0
        optimizer.zero_grad()
        for b in range(n_batches):
            idx = order[b * batch_size:(b + 1) * batch_size]
            ids, mask = _pad([train_seqs[j] for j in idx], pad_id)
            with _autocast(device):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits.float(), labels[idx].to(device))
            (loss / grad_accum).backward()
            running += loss.item() * len(idx)
            if (b + 1) % grad_accum == 0 or b == n_batches - 1:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        proba = predict_proba(model, val_seqs, pad_id, device)
        val_loss = float(-np.log(proba[np.arange(len(v_true)), v_true] + 1e-12).mean())
        val_f1 = f1_score(v_true, proba.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": running / len(order), "val_loss": val_loss,
                        "val_macro_f1": val_f1, "minutes": (time.perf_counter() - start) / 60})
        if verbose:
            print(f"    epoch {epoch} | train loss {running / len(order):.4f} | val loss {val_loss:.4f} "
                  f"| val macro-F1 {val_f1:.4f} | {(time.perf_counter() - start) / 60:.1f} min")
        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, time.perf_counter() - start


class DistilBERTPredictor:
    """Raw texts -> class probabilities. This is the function LIME / ELI5 TextExplainer need."""

    def __init__(self, model, tokenizer, max_len: int, strategy: str = "head", strip_source: bool = False,
                 device="cpu"):
        device = torch.device(device)
        self.model, self.tokenizer = model.to(device).eval(), tokenizer
        self.max_len, self.strategy, self.strip_source, self.device = max_len, strategy, strip_source, device

    def predict_proba(self, texts) -> np.ndarray:
        tok = self.tokenizer
        seqs = [truncate(ids, self.max_len, self.strategy, tok.cls_token_id, tok.sep_token_id)
                for ids in tokenize_texts(tok, texts, self.strip_source)]
        return predict_proba(self.model, seqs, tok.pad_token_id, self.device)

    def save(self, path) -> None:
        path = Path(path)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "predictor.json").write_text(json.dumps(
            {"max_len": self.max_len, "strategy": self.strategy, "strip_source": self.strip_source}))

    @classmethod
    def load(cls, path, device="cpu") -> "DistilBERTPredictor":
        path = Path(path)
        cfg = json.loads((path / "predictor.json").read_text())
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, AutoTokenizer.from_pretrained(path), device=device, **cfg)
