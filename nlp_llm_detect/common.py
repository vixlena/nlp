"""Общий модуль проекта «Детекция русскоязычных новостей, сгенерированных LLM».

Содержит:
- пути проекта и фиксацию seed;
- единое определение «слова» и обрезку текста до L слов;
- загрузку итогового датасета и условия эксперимента с длиной;
- выбор порога на val, метрики и бутстрэп-интервалы по парам;
- единый формат сохранения предсказаний методов.
"""
import os
import random
import re
from itertools import islice

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Фиксирует генераторы случайных чисел Python, NumPy и (если установлен) PyTorch.

    Порядок обхода множеств строк в Python зависит от PYTHONHASHSEED, который нельзя
    поменять внутри уже запущенного процесса, поэтому в проекте мы нигде не полагаемся
    на порядок элементов set — всегда сортируем явно.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Детерминированные свёртки cuDNN: чуть медленнее, зато повторяемо
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Пути. Корень проекта задаётся первой ячейкой ноутбука через PROJECT_DIR.
# ---------------------------------------------------------------------------
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("nlp_llm_detect"))
DATA_DIR = os.path.join(PROJECT_DIR, "data")        # датасеты и сырые генерации
PREDS_DIR = os.path.join(PROJECT_DIR, "preds")      # предсказания методов
FIG_DIR = os.path.join(PROJECT_DIR, "figures")      # рисунки для отчёта

for _d in (DATA_DIR, PREDS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# Единое определение «слова»: буквы (кириллица/латиница) или цифры, допускается
# внутренний дефис или апостроф («из-за», «Coca-Cola», «O'Neill», «2019»).
# Им считаются длины (этап 1), целевая длина генерации (этап 2) и обрезка текстов.
# ---------------------------------------------------------------------------
WORD_PATTERN = r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'’][0-9A-Za-zА-Яа-яЁё]+)*"
WORD_RE = re.compile(WORD_PATTERN)


def words(text: str) -> list:
    """Список слов текста в исходном регистре."""
    return WORD_RE.findall(text)


def count_words(text: str) -> int:
    """Число слов в тексте по единому определению проекта."""
    return len(WORD_RE.findall(text))


def truncate_words(text: str, n_words: int) -> str:
    """Первые n_words слов текста вместе с пунктуацией между ними.

    Текст обрезается сразу после n-го слова: пунктуация после него не сохраняется, так что
    обрезанные тексты обоих классов одинаково заканчиваются «на полуслове» без точки.
    Если слов меньше n_words, текст возвращается целиком.
    """
    matches = list(islice(WORD_RE.finditer(text), n_words))
    if len(matches) < n_words:
        return text
    return text[:matches[-1].end()]


# ---------------------------------------------------------------------------
# Датасет и условия оценки
# ---------------------------------------------------------------------------
TRUNC_LENGTHS = (50, 100, 200, 400)   # эксперимент «качество vs длина текста»


def load_dataset() -> pd.DataFrame:
    """Итоговый датасет этапа 3: по строке на текст, колонки id, pair_id, label, split, text, ..."""
    return pd.read_parquet(os.path.join(DATA_DIR, "dataset.parquet"))


def eval_conditions(df: pd.DataFrame):
    """Наборы текстов для оценки: val и test целиком, а также val и test, обрезанные до L слов.

    Для уровня L берутся только пары, где ОБА текста не короче L слов, иначе точка «400 слов»
    наполовину состояла бы из более коротких текстов. Обрезанный val нужен, чтобы подобрать
    порог под ту же длину (см. val_threshold). Порядок: первым идёт val целиком.
    Возвращает список (условие, DataFrame с колонками id, pair_id, split, label, text).
    """
    cols = ["id", "pair_id", "split", "label", "text"]
    parts = {s: df.loc[df["split"] == s, cols + ["n_words"]] for s in ("val", "test")}
    out = [("full", parts["val"][cols]), ("full", parts["test"][cols])]
    for n in TRUNC_LENGTHS:
        for s in ("val", "test"):
            part = parts[s]
            min_len = part.groupby("pair_id")["n_words"].min()
            ok_pairs = min_len.index[min_len >= n]
            cut = part[part["pair_id"].isin(ok_pairs)][cols].copy()
            if cut.empty:   # нет пар такой длины: условие пропускается, порог возьмётся с полного val
                continue
            cut["text"] = cut["text"].map(lambda t: truncate_words(t, n))
            out.append((f"L{n}", cut))
    return out


# ---------------------------------------------------------------------------
# Порог, метрики, бутстрэп
# ---------------------------------------------------------------------------
def choose_threshold(y_true, scores) -> float:
    """Порог с максимальной accuracy на данной выборке (классы сбалансированы).

    Кандидаты — середины между соседними различными значениями скора, плюс крайние.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]])
    # accuracy для всех порогов разом: сортируем скоры и считаем, сколько единиц/нулей выше порога
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    pos_total, neg_total = y.sum(), len(y) - y.sum()
    idx = np.searchsorted(s_sorted, cands, side="right")   # сколько скоров ≤ порога
    pos_below = np.concatenate([[0], np.cumsum(y_sorted)])[idx]
    neg_below = idx - pos_below
    acc = (pos_total - pos_below + neg_below) / len(y)
    return float(cands[int(np.argmax(acc))])


def val_threshold(preds: pd.DataFrame, condition: str = "full") -> float:
    """Порог для условия condition, подобранный на val той же длины.

    Если обрезанного val в предсказаниях нет, берётся порог с полного val.
    """
    v = preds[(preds["split"] == "val") & (preds["condition"] == condition)]
    if v.empty:
        v = preds[(preds["split"] == "val") & (preds["condition"] == "full")]
    return choose_threshold(v["label"], v["score"])


def binary_metrics(y_true, scores, threshold: float) -> dict:
    """accuracy и F1 (класс 1 — генерация) при пороге, ROC-AUC по скорам."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    pred = (s > threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")}


def bootstrap_metrics(df: pd.DataFrame, threshold: float, n_boot: int = 1000, seed: int = SEED,
                      alpha: float = 0.05) -> pd.DataFrame:
    """Точечные оценки и бутстрэп-интервалы (по умолчанию 95 %) для accuracy, F1, ROC-AUC.

    Ресэмплятся ПАРЫ (кластерный бутстрэп): два текста одной пары связаны общей темой,
    и ресэмплинг отдельных текстов дал бы слишком узкие интервалы.
    df: колонки pair_id, label, score.
    """
    rng = np.random.default_rng(seed)
    point = binary_metrics(df["label"], df["score"], threshold)
    # Строки, сгруппированные по парам: пара p занимает позиции starts[p] … starts[p] + counts[p] − 1
    codes, uniques = pd.factorize(df["pair_id"])
    order = np.argsort(codes, kind="stable")
    y = df["label"].to_numpy()[order]
    s = df["score"].to_numpy(dtype=float)[order]
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_pairs = len(uniques)
    boot = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(0, n_pairs, n_pairs)            # пары с возвращением
        c = counts[pick]
        offsets = np.repeat(np.cumsum(c) - c, c)            # начало каждой выбранной пары в выборке
        idx = np.repeat(starts[pick], c) + (np.arange(c.sum()) - offsets)
        m = binary_metrics(y[idx], s[idx], threshold)
        for k in m:
            boot[k].append(m[k])
    rows = []
    for k, v in point.items():
        lo, hi = np.nanpercentile(boot[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append({"metric": k, "value": v, "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Предсказания методов: единый формат для сводки (этап 8)
# ---------------------------------------------------------------------------
PRED_COLUMNS = ["method", "condition", "split", "id", "pair_id", "label", "score"]


def save_predictions(method: str, frames: list) -> str:
    """Сохраняет предсказания метода в preds/<method>.parquet.

    frames — список DataFrame с колонками condition, split, id, pair_id, label, score.
    score — чем больше, тем вероятнее генерация (вероятность, решающая функция или LLR).
    """
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "method", method)
    missing = set(PRED_COLUMNS) - set(out.columns)
    if missing:
        raise ValueError(f"В предсказаниях нет колонок {sorted(missing)}")
    path = os.path.join(PREDS_DIR, f"{method}.parquet")
    out[PRED_COLUMNS].to_parquet(path, index=False)
    return path


def load_predictions(method: str = None) -> pd.DataFrame:
    """Предсказания одного метода или всех сохранённых методов."""
    if method is not None:
        return pd.read_parquet(os.path.join(PREDS_DIR, f"{method}.parquet"))
    files = sorted(f for f in os.listdir(PREDS_DIR) if f.endswith(".parquet"))
    return pd.concat([pd.read_parquet(os.path.join(PREDS_DIR, f)) for f in files], ignore_index=True)
