# Tính ROUGE và BERTScore.
import numpy as np
from rouge_score import rouge_scorer, scoring

from .common import sent_newlines

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


def rouge_scores(predictions, references, seed=0):
    preds = [sent_newlines(p) for p in predictions]
    refs = [sent_newlines(r) for r in references]
    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    np.random.seed(seed)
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


def bertscore(predictions, references, model_type="bert-base-uncased", batch_size=64, device=None,
              num_layers=None):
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
