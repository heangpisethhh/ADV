"""Transparent educational implementation of sentence-level BLEU.

Tokenization is whitespace-based (lowercased, punctuation stripped).
For publishable MT results, prefer corpus BLEU with standardized tokenization
(e.g., SacreBLEU), rather than this classroom demonstration.
"""
from collections import Counter
from dataclasses import dataclass
import math
import re


def tokenize(sentence: str) -> list[str]:
    return re.findall(r"\b\w+(?:'\w+)?\b", sentence.lower(), flags=re.UNICODE)


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


@dataclass
class NgramDetail:
    order: int
    matched: int
    total: int
    precision: float
    phrases: list[dict]


@dataclass
class BLEUResult:
    score: float
    bp: float
    candidate_length: int
    reference_length: int
    details: list[NgramDetail]
    smoothing: str
    effective_order: int


def calculate_bleu(candidate: str, reference: str, max_order: int = 4,
                   smoothing: str = 'add-one') -> BLEUResult:
    """BLEU for ONE generated sentence vs ONE reference.

    Uses clipped n-gram precision, BP, equally-weighted geometric mean.
    Effective order = min(max_order, candidate length), so short classroom
    examples don't include n-grams that cannot exist.
    'add-one' is a simple educational smoothing variant, NOT standardized BLEU.
    'none' reproduces unsmoothed BLEU for available orders.
    """
    if not 1 <= max_order <= 4:
        raise ValueError('max_order must be between 1 and 4')
    if smoothing not in ('add-one', 'none'):
        raise ValueError("smoothing must be 'add-one' or 'none'")
    ct, rt = tokenize(candidate), tokenize(reference)
    if not ct or not rt:
        raise ValueError('Both generated text and reference must contain words.')
    order = min(max_order, len(ct))
    details = []
    for n in range(1, order+1):
        candidate_counts = Counter(ngrams(ct, n))
        reference_counts = Counter(ngrams(rt, n))
        matched = sum(min(count, reference_counts.get(phrase, 0))
                      for phrase, count in candidate_counts.items())
        total = sum(candidate_counts.values())
        p = ((matched + 1) / (total + 1)) if smoothing == 'add-one' else matched / total
        detail_phrases = [
            {'phrase': ' '.join(phrase), 'candidate_count': count,
             'reference_count': reference_counts.get(phrase, 0),
             'clipped_matches': min(count, reference_counts.get(phrase, 0))}
            for phrase, count in candidate_counts.items()
        ]
        details.append(NgramDetail(n, matched, total, p, detail_phrases))
    c, r = len(ct), len(rt)
    bp = 1.0 if c >= r else math.exp(1 - r/c)
    score = bp * math.exp(sum(math.log(d.precision) for d in details)/order) \
        if all(d.precision > 0 for d in details) else 0.0
    return BLEUResult(score, bp, c, r, details, smoothing, order)


if __name__ == '__main__':
    reference = 'the cat is sitting on the mat'
    candidate = 'the cat is on the mat'
    result = calculate_bleu(candidate, reference)
    print(f'BLEU = {result.score * 100:.2f}/100  | BP = {result.bp:.4f}')
    for d in result.details:
        print(f'{d.order}-gram: {d.matched}/{d.total} matches; precision {d.precision:.4f}')
