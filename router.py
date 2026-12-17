"""Intent classification with a validation-selected human review policy."""
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from dataset import dataset


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return np.array([r["text"] for r in rows]), np.array([r["category"] for r in rows])


def normalized(text):
    return " ".join(text.casefold().split())


def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, sublinear_tf=True)),
    ])


def margin(scores):
    top = np.sort(scores, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def select_threshold(scores, correct, target=0.95):
    """Maximize coverage among tied-score boundaries meeting empirical accuracy."""
    if not len(scores):
        return None
    order = np.argsort(-scores)
    gaps = scores[order]
    accuracy = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    boundary = np.r_[gaps[:-1] != gaps[1:], True]
    valid = np.flatnonzero(boundary & (accuracy >= target))
    return float(gaps[valid[-1]]) if len(valid) else None


def metrics(y, predicted):
    return dict(accuracy=accuracy_score(y, predicted),
                macro_f1=f1_score(y, predicted, average="macro"))


def route(bundle, text):
    encoder, model, threshold = bundle
    row = encoder.transform([text])
    if not row.nnz:
        return dict(action="review", reason="no known features", candidates=[])
    scores = model.decision_function(row)[0]
    ids = scores.argsort()[::-1][:3]
    gap = float(scores[ids[0]] - scores[ids[1]])
    # Group active word and bigram contributions for the top prediction.
    words = encoder.transformer_list[0][1].vocabulary_
    indices = set(row.indices)
    active = {i: w for w, i in words.items() if i in indices}
    weights = sorted(((float(v * model.coef_[ids[0], i]), active[i])
                      for i, v in zip(row.indices, row.data) if i in active), reverse=True)
    return dict(action="route" if threshold is not None and gap >= threshold else "review",
                margin=gap, threshold=threshold, candidates=model.classes_[ids].tolist(),
                supporting_terms=[w for v, w in weights if v > 0][:5])


def train():
    root = dataset()
    x, y = read(root / "train.csv")
    test, truth = read(root / "test.csv")
    groups = np.array([normalized(t) for t in x])
    held_out = set(map(normalized, test))
    keep = np.array([g not in held_out for g in groups])
    x, y, groups = x[keep], y[keep], groups[keep]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fit, val = next(splitter.split(x, y, groups))
    encoder = features()
    a = encoder.fit_transform(x[fit])
    b, c = encoder.transform(x[val]), encoder.transform(test)
    nb = ComplementNB(alpha=0.1).fit(a, y[fit])
    model = LinearSVC(C=2, dual=True, random_state=42, max_iter=5000).fit(a, y[fit])
    threshold = select_threshold(margin(model.decision_function(b)), model.predict(b) == y[val])
    predicted = model.predict(c)
    scores = model.decision_function(c)
    accepted = margin(scores) >= (threshold if threshold is not None else np.inf)
    mistakes = Counter((t, p) for t, p in zip(truth, predicted) if t != p)
    report = dict(excluded_overlap=int((~keep).sum()), fit=len(fit), validation=len(val), test=len(test), intents=len(model.classes_),
                  complement_nb=metrics(truth, nb.predict(c)), svm=metrics(truth, predicted),
                  top3=float(np.mean(np.any(model.classes_[scores.argsort()[:, -3:]]
                                           == truth[:, None], axis=1))),
                  threshold=threshold, routed=int(accepted.sum()), coverage=float(accepted.mean()),
                  routed_accuracy=accuracy_score(truth[accepted], predicted[accepted])
                  if accepted.any() else None,
                  common_errors=[dict(actual=t, predicted=p, count=n)
                                 for (t, p), n in mistakes.most_common(8)])
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump((encoder, model, threshold), "artifacts/router.joblib", compress=3)
    Path("report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
