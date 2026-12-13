"""Метрика из условия: F1 по каждой вертикали, потом среднее (макро-F1)."""
import pandas as pd

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def f1_by_vertical(verticals, gold, pred):
    res = {}
    df = pd.DataFrame({"v": list(verticals), "g": list(gold), "p": list(pred)})
    for v in VERTICALS:
        d = df[df.v == v]
        P = (d.p != "NONE").sum()
        T = (d.g != "NONE").sum()
        C = ((d.p != "NONE") & (d.p == d.g)).sum()
        res[v] = 2 * C / (P + T) if (P + T) > 0 else 0.0
    res["macro"] = sum(res[v] for v in VERTICALS) / 4
    return res
