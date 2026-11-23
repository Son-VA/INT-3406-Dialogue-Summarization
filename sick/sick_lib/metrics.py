# ROUGE and BERTScore computed like upstream src/inference.py.
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from rouge_score import rouge_scorer, scoring

from .common import sent_newlines

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


def rouge_scores(predictions: List[str], references: List[str], seed: int = 0) -> Dict[str, dict]:
    # ROUGE as upstream: stemming, newline-split sentences, bootstrap mid F1 x 100.
    preds = [sent_newlines(p) for p in predictions]
    refs = [sent_newlines(r) for r in references]
    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    np.random.seed(seed)  # BootstrapAggregator uses numpy's global RNG
    agg = scoring.BootstrapAggregator()
    per_sample = []
    for ref, pred in zip(refs, preds):
        s = scorer.score(ref, pred)
        agg.add_scores(s)
        per_sample.append({k: v.fmeasure * 100 for k, v in s.items()})
    res = agg.aggregate()
    out = {}
    for k in ROUGE_TYPES:
        out[k] = {
            "mid": round(res[k].mid.fmeasure * 100, 4),
            "low": round(res[k].low.fmeasure * 100, 4),
            "high": round(res[k].high.fmeasure * 100, 4),
            "mean": round(float(np.mean([p[k] for p in per_sample])) if per_sample else 0.0, 4),
        }
    return {"aggregate": out, "per_sample": per_sample}


def bertscore(predictions: List[str], references: List[str], model_type: str = "bert-base-uncased",
              batch_size: int = 64, device: Optional[str] = None,
              num_layers: Optional[int] = None) -> Dict[str, float]:
    # BERTScore F1 as upstream: bert-base-uncased, no rescaling.
    from bert_score import score
    preds = [sent_newlines(p) for p in predictions]
    refs = [sent_newlines(r) for r in references]
    P, R, F = score(preds, refs, model_type=model_type, lang="en", batch_size=batch_size,
                    device=device, verbose=False, num_layers=num_layers)
    return {
        "model_type": model_type,
        "precision": round(P.mean().item() * 100, 4),
        "recall": round(R.mean().item() * 100, 4),
        "f1": round(F.mean().item() * 100, 4),
        "per_sample_f1": [round(x * 100, 4) for x in F.tolist()],
    }
