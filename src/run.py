"""Запуск решения.

    python src/run.py cv      # кросс-валидация на train+val, подбор порогов -> thresholds.json
    python src/run.py final   # обучение на train+val, предсказание test.csv -> answer.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build
from metric import f1_by_vertical, VERTICALS
from model import fit, make_matrix, best_per_dialog, predict_with_thr, tune_thresholds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def read(name):
    # dtype=str и keep_default_na=False: chat_id остаётся строкой, "NONE" не превращается в пропуск
    return pd.read_csv(os.path.join(DATA, name + ".csv"), dtype=str, keep_default_na=False)


def cv():
    al = pd.concat([read("train"), read("val")], ignore_index=True)
    X = build(al)
    rng = np.random.RandomState(0)
    fold_of = dict(zip(al.chat_id, rng.randint(0, 5, len(al))))
    X["fold"] = X.chat_id.map(fold_of)
    oof = np.zeros(len(X))
    for f in range(5):
        tr, te = X[X.fold != f], X[X.fold == f]
        model, vec = fit(tr)
        oof[te.index] = model.predict(make_matrix(te, vec)[0])
        print("fold", f, "done", flush=True)
    best = best_per_dialog(X, oof)
    thr = tune_thresholds(al, best)
    pred = predict_with_thr(al, best, thr)
    print("пороги:", thr)
    print("F1 по вертикалям (OOF):", f1_by_vertical(al.vertical, al.target, pred))
    base = predict_with_thr(al, best, {v: 0.5 for v in VERTICALS})
    print("для сравнения, порог 0.5:", f1_by_vertical(al.vertical, al.target, base))
    json.dump(thr, open(os.path.join(ROOT, "thresholds.json"), "w"), indent=1)


def final():
    thr = json.load(open(os.path.join(ROOT, "thresholds.json")))
    al = pd.concat([read("train"), read("val")], ignore_index=True)
    test = read("test")
    model, vec = fit(build(al))
    Xte = build(test, with_target=False)
    best = best_per_dialog(Xte, model.predict(make_matrix(Xte, vec)[0]))
    pred = predict_with_thr(test, best, thr)
    out = pd.DataFrame({"chat_id": test.chat_id, "target_price": pred})
    out.to_csv(os.path.join(ROOT, "answer.csv"), index=False, encoding="utf-8")
    print("answer.csv сохранён:", out.shape, "доля NONE:", round((out.target_price == "NONE").mean(), 3))


if __name__ == "__main__":
    {"cv": cv, "final": final}[sys.argv[1]]()
