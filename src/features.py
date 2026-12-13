"""Признаки для кандидатов-цен.

Одна строка = один кандидат (кусочек текста реплики покупателя).
Метка = 1, если текст кандидата в точности равен target диалога.
"""
import json
import re

import numpy as np
import pandas as pd

from candidates import find_candidates

TOK = re.compile(r"\d+|[^\W\d_]+|[^\w\s]", re.U)

MULT_VALUE = [
    (re.compile(r"^(миллион|мильон|млн|мл|мил|лям|м)", re.I), 1e6),
    (re.compile(r"^(кк)", re.I), 1e6),
    (re.compile(r"^(тыс|тыщ|тыч|тч|тр|т\.р|т|к)", re.I), 1e3),
]


def norm_tok(t):
    t = t.lower()
    return "N" if t.isdigit() else t


def tokens(text):
    return [norm_tok(t) for t in TOK.findall(text)]


def parse_number(s):
    """'80 000' -> 80000, '1.335.000' -> 1335000, '12,5' -> 12.5"""
    s = s.replace("\u00a0", " ").strip()
    s2 = s.replace(" ", "")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s2):
        return float(re.sub(r"[.,]", "", s2))
    s2 = s2.replace(",", ".")
    if s2.count(".") > 1:
        s2 = s2.replace(".", "")
    try:
        return float(s2)
    except ValueError:
        return np.nan


def occurrence_value(text, start, cands_of_occ):
    """Числовое значение места в тексте с учётом множителя (к, тыс, млн)."""
    num_end = min(e for s, e, k in cands_of_occ if k == "num")
    val = parse_number(text[start:num_end])
    longest = max(e for s, e, k in cands_of_occ)
    tail = text[num_end:longest].strip().lstrip(".")
    for rx, mul in MULT_VALUE:
        if rx.match(tail):
            return val * mul
    return val


def suffix_of(text, s, e):
    """Буквенная часть кандидата ('тыс', 'р', ...)."""
    return re.sub(r"[\d\s.,\u00a0]+", "", text[s:e]).lower()


def dialog_rows(chat_id, vertical, msgs, target=None):
    buyer_idx = [i for i, m in enumerate(msgs) if not m["side"]]
    seller_text = " ".join(m["text"] for m in msgs if m["side"])
    # числа, которые называл продавец (чтобы понять, что покупатель повторяет чужую цену)
    seller_vals = set()
    seller_list = []
    for m in msgs:
        if m["side"]:
            cs = find_candidates(m["text"])
            for s0 in sorted({c[0] for c in cs}):
                occ = [c for c in cs if c[0] == s0]
                if any(c[2] == "num" for c in occ):
                    v = occurrence_value(m["text"], s0, occ)
                    if v == v:
                        seller_vals.add(v)
                        seller_list.append(v)

    s_last = seller_list[-1] if seller_list else np.nan
    s_max = max(seller_list) if seller_list else np.nan
    occs = []  # (msg_i, start, value, variants)
    for bi, i in enumerate(buyer_idx):
        text = msgs[i]["text"]
        cs = find_candidates(text)
        for s0 in sorted({c[0] for c in cs}):
            occ = [c for c in cs if c[0] == s0]
            if any(c[2] == "num" for c in occ):
                val = occurrence_value(text, s0, occ)
            elif any(c[2] == "word" for c in occ):
                w = text[s0:occ[0][1]].lower()
                val = 1e6 if re.search(r"милли|мильо|лям", w) else np.nan
            else:
                val = np.nan
            occs.append((bi, i, s0, val, occ))

    vals = [o[3] for o in occs if o[3] == o[3]]
    maxv = max(vals) if vals else np.nan
    uniq_desc = sorted(set(vals), reverse=True)
    n_occ = len(occs)
    rows = []
    for oi, (bi, i, s0, val, occ) in enumerate(occs):
        text = msgs[i]["text"]
        prev_seller = ""
        for j in range(i - 1, -1, -1):
            if msgs[j]["side"]:
                prev_seller = msgs[j]["text"]
                break
        for (s, e, kind) in occ:
            cand = text[s:e]
            left = tokens(text[:s])[-6:]
            right = tokens(text[e:])[:4]
            toks = ["V_" + vertical, "K_" + kind, "SUF_" + suffix_of(text, s, e)]
            for k, t in enumerate(reversed(left[-3:]), 1):
                toks.append(f"L{k}_{t}")
            for t in left:
                toks.append("LB_" + t)
            for k, t in enumerate(right[:3], 1):
                toks.append(f"R{k}_{t}")
            for t in right:
                toks.append("RB_" + t)
            for t in set(tokens(text)):
                toks.append("MB_" + t)
            for t in set(tokens(prev_seller)):
                toks.append("PS_" + t)
            if text[s - 1:s] == " " or s == 0:
                toks.append("SP_before")
            echo = int(val == val and val in seller_vals)
            rank_val = (uniq_desc.index(val) + 1) if val == val else -1
            row = {
                "chat_id": chat_id, "vertical": vertical, "cand": cand,
                "tokens": " ".join(toks),
                "n_buyer": len(buyer_idx), "n_msgs": len(msgs),
                "buyer_pos_from_end": len(buyer_idx) - 1 - bi,
                "msg_pos_from_end": len(msgs) - 1 - i,
                "msg_len": len(text), "start_rel": s / max(len(text), 1),
                "seller_before": int(any(m["side"] for m in msgs[:i])),
                "n_occ": n_occ, "occ_from_end": n_occ - 1 - oi, "occ_idx": oi,
                "log_val": np.log10(val) if val == val and val > 0 else -1,
                "is_max": int(val == val and val == maxv),
                "rank_val": rank_val,
                "ratio_max": (val / maxv) if val == val and maxv == maxv and maxv > 0 else -1,
                "echo_seller": echo,
                "s_last_log": np.log10(s_last) if s_last == s_last and s_last > 0 else -1,
                "ratio_s_last": (val / s_last) if val == val and s_last == s_last and s_last > 0 else -1,
                "ratio_s_max": (val / s_max) if val == val and s_max == s_max and s_max > 0 else -1,
                "n_seller_vals": len(seller_list),
                "has_q": int("?" in text),
                "n_uniq_vals": len(uniq_desc),
                "cand_len": len(cand),
                "has_dot_or_comma": int(bool(re.search(r"[.,]", cand))),
                "n_digits": sum(ch.isdigit() for ch in cand),
                "is_digit_only": int(cand.isdigit()),
                "cand_upper": int(any(ch.isupper() for ch in cand)),
                "label": int(target is not None and target != "NONE" and cand == target),
            }
            rows.append(row)
    return rows


def build(df, with_target=True):
    all_rows = []
    for r in df.itertuples(index=False):
        msgs = json.loads(r.payload)
        all_rows += dialog_rows(r.chat_id, r.vertical, msgs, r.target if with_target else None)
    return pd.DataFrame(all_rows)
