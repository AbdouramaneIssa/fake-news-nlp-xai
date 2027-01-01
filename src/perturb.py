"""Text perturbations for the robustness tests (docs/GUIDE_EQUIPE.md, section 6.2 d).

    from src.perturb import typos, negate, strip_artifacts, formatting, no_punctuation
    typos("Says the economy grew 3 percent.", rate=0.10, seed=42)

Every function takes and returns a RAW text (the models clean it themselves) and is deterministic.
"""
import random
import re

from src.preprocess import strip_source_marks

WORD = re.compile(r"[A-Za-z]{3,}")          # words long enough to receive a typo
# "be" and modal verbs are always auxiliaries here. "has / have / had" only when a past participle follows
# ("has passed" -> "has not passed"), otherwise they are the main verb ("had an individual mandate").
# "do / does / did" are left out: they would need the verb after them to be in its base form.
BE_MODALS = ("is", "are", "was", "were", "will", "would", "can", "could", "should", "may", "might", "must")
PARTICIPLE = r"(?:been|\w+(?:ed|en|wn|ne)|made|said|paid|spent|told|led|cut|put|got|lost|won|sold|kept|left|brought|bought|thought|built|sent|held|run|hit|set)"
AUX = re.compile(r"\b(?:(?:" + "|".join(BE_MODALS) + r")|(?:has|have|had)(?=\s+(?:\w+ly\s+)?" + PARTICIPLE + r"\b))"
                 r"\b(?!\s+not\b|n't)", re.IGNORECASE)
NEGATED = re.compile(r"\b(?:not|never|no)\b|n't\b", re.IGNORECASE)


def _typo(word: str, rng: random.Random) -> str:
    """Swap two neighbouring letters, or delete one letter (first letter kept, as in real typos)."""
    i = rng.randrange(1, len(word) - 1)
    if rng.random() < 0.5 and word[i] != word[i + 1]:     # swapping two identical letters would change nothing
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i + 1:]


def typos(text: str, rate: float, seed: int = 42) -> str:
    """Put one typo in `rate` of the words (at least one word), chosen at random."""
    spans = [m.span() for m in WORD.finditer(text)]
    if not spans:
        return text
    rng = random.Random(f"{seed}-{text}")      # same text + same seed -> same typos, whatever the order
    k = max(1, round(rate * len(spans)))
    chosen = sorted(rng.sample(spans, min(k, len(spans))), reverse=True)
    for start, end in chosen:                  # from the end, so earlier offsets stay valid
        text = text[:start] + _typo(text[start:end], rng) + text[end:]
    return text


def can_negate(text: str) -> bool:
    """True if the statement has an auxiliary verb and no negation yet."""
    return bool(AUX.search(text)) and not NEGATED.search(text)


def negate(text: str) -> str:
    """Insert "not" after the first auxiliary verb: "is" -> "is not". Unchanged if there is none."""
    return AUX.sub(lambda m: f"{m[0]} not", text, count=1)


def strip_artifacts(text: str) -> str:
    """Remove the source marks: "CITY (Reuters) -" dateline, "Reuters", "via", "Featured image" credits."""
    return re.sub(r"\s+", " ", strip_source_marks(text)).strip()


def formatting(text: str) -> str:
    """Everything in lowercase, and no "!" or "?"."""
    return re.sub(r"[!?]", " ", text).lower()


def no_punctuation(text: str) -> str:
    """Remove every punctuation sign (Ali's ablation showed punctuation is a strong signal on ISOT)."""
    return re.sub(r"[^\w\s]|_", " ", text)
