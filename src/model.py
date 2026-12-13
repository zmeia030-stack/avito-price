"""Обучение модели выбора кандидата и подбор порогов по вертикалям."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.feature_extraction.text import CountVectorizer

from metric import f1_by_vertical, VERTICALS

NUM_COLS = ["n_buyer", "n_msgs", "buyer_pos_from_end", "msg_pos_from_end", "msg_len",
            "start_rel", "seller_before", "n_occ", "occ_from_end", "occ_idx", "log_val",
            "is_max", "rank_val", "ratio_max", "echo_seller", "s_last_log", "ratio_s_last",
            "ratio_s_max", "n_seller_vals", "has_q", "n_uniq_vals", "cand_len",
            "has_dot_or_comma", "n_digits", "is_digit_only", "cand_upper"]

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=20,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, verbose=-1, seed=42)


def make_matrix(X, vec=None):
    if vec is None:
        vec = CountVectorizer(analyzer=str.split, binary=True, min_df=5, lowercase=False)
        bow = vec.fit_transform(X.tokens)
    else:
        bow = vec.transform(X.tokens)
    dense = sp.csr_matrix(X[NUM_COLS].values.astype(np.float32))
    return sp.hstack([dense, bow]).tocsr().astype(np.float32), vec


ROUNDS = 800


def fit(Xtr, rounds=ROUNDS):
    M, vec = make_matrix(Xtr)
    model = lgb.train(PARAMS, lgb.Dataset(M, Xtr.label.values), num_boost_round=rounds)
    return model, vec


def best_per_dialog(X, prob):
    """Для каждого диалога оставляем кандидата с максимальной вероятностью."""
    d = X[["chat_id", "cand"]].copy()
    d["p"] = prob
    d = d.sort_values("p", ascending=False).drop_duplicates("chat_id")
    return d.set_index("chat_id")


def predict_with_thr(df, best, thr):
    cand = best["cand"].to_dict()
    prob = best["p"].to_dict()
    out = []
    for cid, v in zip(df.chat_id, df.vertical):
        if cid in cand and prob[cid] >= thr[v]:
            out.append(cand[cid])
        else:
            out.append("NONE")
    return out


def tune_thresholds(df, best, grid=np.arange(0.05, 0.96, 0.01)):
    """Для каждой вертикали берём порог, при котором F1 максимален."""
    thr = {}
    for v in VERTICALS:
        d = df[df.vertical == v]
        cand = d.chat_id.map(best["cand"]).fillna("NONE").values
        prob = d.chat_id.map(best["p"]).fillna(0).values
        gold = d.target.values
        T = (gold != "NONE").sum()
        right = (cand == gold) & (cand != "NONE")
        scores = []
        for t in grid:
            take = (prob >= t) & (cand != "NONE")
            P = take.sum()
            C = (take & right).sum()
            scores.append(2 * C / (P + T) if P + T else 0)
        thr[v] = float(grid[int(np.argmax(scores))])
    return thr
