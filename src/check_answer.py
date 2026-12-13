"""Проверка answer.csv перед отправкой: заголовок, число строк, идентификаторы, пустые поля."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = pd.read_csv(os.path.join(ROOT, "answer.csv"), dtype=str, keep_default_na=False)
t = pd.read_csv(os.path.join(ROOT, "data", "test.csv"), dtype=str, keep_default_na=False)
assert list(a.columns) == ["chat_id", "target_price"], "неверный заголовок"
assert len(a) == len(t), "число строк не совпадает с test.csv"
assert a.chat_id.is_unique, "дубли chat_id"
assert set(a.chat_id) == set(t.chat_id), "наборы chat_id отличаются"
assert (a.target_price != "").all(), "есть пустые значения"
assert not a.target_price.str.contains("none").any(), "NONE должен быть заглавными"
print("answer.csv в порядке:", len(a), "строк")
