#!/usr/bin/env python3
"""Диагностика LaTeX-диссертации: структура, ритм предложений, паттерны ИИ-текста.

Примеры:
  python3 analyze.py thesis/main.tex                       # полный отчёт в Markdown
  python3 analyze.py thesis/main.tex --unit 3              # только раздел CH03
  python3 analyze.py thesis/main.tex --details --top 20    # все места срабатываний
  python3 analyze.py thesis/main.tex --baseline thesis_optimization/original/main.tex
  python3 analyze.py thesis/main.tex --format json --out analysis.json

Все числа — ориентиры для ручной проверки. Скрипт не оценивает «процент ИИ»
и не заменяет внешние детекторы. Главный сигнал — отклонение раздела
от медианы всей работы: разделы, написанные иначе, чем остальной текст,
выделяются сильнее, чем по абсолютным порогам.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texparse import (MATH_TOKEN, REF_TOKEN, Document, lemma_backend,  # noqa: E402
                      lemmas_of, mattr)

HERE = os.path.dirname(os.path.abspath(__file__))
CATEGORIES = ["C", "L", "S", "T", "F", "ST"]
CATEGORY_NAMES = {"C": "содержание", "L": "язык", "S": "структура", "T": "тон",
                  "F": "оформление", "ST": "статистика"}
SHORT_WORDS = 8
LONG_WORDS = 40
MIN_WORDS_FOR_MEDIAN = 300


def load_lexicon(path: Optional[str] = None) -> dict:
    with open(path or os.path.join(HERE, "lexicon_ru.json"), encoding="utf-8") as fh:
        lex = json.load(fh)
    for p in lex["patterns"]:
        flags = re.IGNORECASE
        if p.get("cond") == "sentence_start":
            flags = 0          # учитывать регистр: шаблон начинается с заглавной буквы
        p["_re"] = [re.compile(r, flags) for r in p["regex"]]
    return lex


# --------------------------------------------------------------------------
# Сбор срабатываний
# --------------------------------------------------------------------------

def _sentence_at(p, off):
    for s in p.sentences:
        if s.start <= off < s.end:
            return s
    return p.sentences[-1] if p.sentences else None


def collect_hits(doc: Document, lex: dict) -> List[dict]:
    hits: List[dict] = []
    weights = lex["weights"]
    for pi, p in enumerate(doc.paragraphs):
        text = doc.masked[p.start:p.end]
        for pat in lex["patterns"]:
            cond = pat.get("cond")
            for rx in pat["_re"]:
                for m in rx.finditer(text):
                    off = p.start + m.start()
                    sent = _sentence_at(p, off)
                    if sent is None:
                        continue
                    if cond == "no_cite_in_sentence" and "\\cite" in doc.raw[sent.start:sent.end]:
                        continue
                    if cond == "no_number_in_sentence" and re.search(r"\d|" + MATH_TOKEN, sent.text):
                        continue
                    if cond == "sentence_start" and doc.masked[sent.start:off].strip():
                        continue
                    hits.append({
                        "id": pat["id"], "category": pat["category"], "risk": pat["risk"],
                        "name": pat["name"], "weight": weights[pat["risk"]],
                        "mode": pat.get("mode", "hit"),
                        "offset": off, "where": doc.where(off), "unit": p.unit,
                        "paragraph": pi, "match": " ".join(m.group(0).split()),
                    })
        # L05: ротация синонимов внутри абзаца
        lem = [w.lower() for w in p.words]
        for grp in lex.get("synonym_groups", []):
            found = sorted({st for st in grp["stems"] if any(w.startswith(st) for w in lem)})
            if len(found) >= grp["min_distinct"]:
                hits.append({
                    "id": grp["id"], "category": "L", "risk": "medium",
                    "name": f"Ротация синонимов: {grp['name']}", "weight": weights["medium"],
                    "mode": "hit", "offset": p.start, "where": doc.where(p.start),
                    "unit": p.unit, "paragraph": pi, "match": ", ".join(found),
                })
        # S03: абзац закрывается итоговой фразой
        if p.kind == "prose" and len(p.sentences) >= 3:
            last = p.sentences[-1].text
            for opener in lex.get("summary_openers", []):
                if last.startswith(opener):
                    off = p.sentences[-1].start
                    hits.append({
                        "id": "S03", "category": "S", "risk": "low",
                        "name": "Абзац закрывается итоговой фразой", "weight": weights["low"],
                        "mode": "hit", "offset": off, "where": doc.where(off), "unit": p.unit,
                        "paragraph": pi, "match": opener,
                    })
                    break
    return hits


def flat_runs(sentences, min_len: int = 4) -> List[dict]:
    """Серии из ≥ min_len предложений почти одинаковой длины (ST02)."""
    runs: List[dict] = []
    i, n = 0, len(sentences)
    while i < n:
        j = i + 1
        while j < n:
            lens = [len(s.words) for s in sentences[i:j + 1]]
            mean = sum(lens) / len(lens)
            if max(lens) - min(lens) <= max(4, 0.25 * mean):
                j += 1
            else:
                break
        if j - i >= min_len:
            runs.append({"start": sentences[i].start, "count": j - i,
                         "lengths": [len(s.words) for s in sentences[i:j]]})
            i = j
        else:
            i += 1
    return runs


# --------------------------------------------------------------------------
# Метрики раздела
# --------------------------------------------------------------------------

def unit_metrics(doc: Document, unit, hits: List[dict], lex: dict) -> dict:
    u = unit.index
    prose = doc.prose_sentences(u)
    all_words: List[str] = []
    for p in unit.paragraphs:
        all_words.extend(p.words)
    n_words = sum(1 for w in all_words if w not in (MATH_TOKEN, REF_TOKEN))
    lens = [len(s.words) for s in prose]
    mean = statistics.mean(lens) if lens else 0.0
    std = statistics.pstdev(lens) if len(lens) > 1 else 0.0
    runs: List[dict] = []
    for p in unit.paragraphs:
        if p.kind == "prose":
            runs.extend(flat_runs(p.sentences))
    para_lens = [len(p.words) for p in unit.paragraphs if p.kind == "prose"]
    raw_unit = doc.raw[unit.start:unit.end]
    masked_unit = doc.masked[unit.start:unit.end]
    k = 1000 / n_words if n_words else 0.0

    uh = [h for h in hits if h["unit"] == u]
    weighted = {}
    by_cat: Dict[str, float] = defaultdict(float)
    for h in uh:
        if h["mode"] == "hit":
            by_cat[h["category"]] += h["weight"]
    density = {}
    for pat in lex["patterns"]:
        if pat.get("mode") == "density":
            cnt = sum(1 for h in uh if h["id"] == pat["id"])
            density[pat["id"]] = {"name": pat["name"], "count": cnt,
                                  "per_1000": round(cnt * k, 2),
                                  "warn": n_words >= MIN_WORDS_FOR_MEDIAN
                                  and cnt * k > pat.get("per_1000_warn", 1e9)}

    for c in CATEGORIES:
        weighted[c] = round(by_cat.get(c, 0.0) * k, 1)
    weighted["ST"] = round((by_cat.get("ST", 0.0) + 2 * len(runs)) * k, 1)

    openers = Counter(" ".join(s.text.split()[:2]).lower() for s in prose if len(s.words) >= 3)
    para_openers = Counter(" ".join(p.sentences[0].text.split()[:2]).lower()
                           for p in unit.paragraphs if p.kind == "prose" and p.sentences)

    return {
        "uid": unit.uid, "title": unit.title, "where": doc.where(unit.start),
        "words": n_words, "paragraphs": len(unit.paragraphs),
        "sentences": len(prose),
        "formulas": sum(1 for a, _ in doc.math_spans if unit.start <= a < unit.end),
        "cites": sum(1 for a, _ in doc.cites if unit.start <= a < unit.end),
        "floats": sum(1 for a, _, _ in doc.float_spans if unit.start <= a < unit.end),
        "sent_mean": round(mean, 1), "sent_std": round(std, 1),
        "sent_cv": round(std / mean, 2) if mean else 0.0,
        "share_short": round(sum(1 for x in lens if x <= SHORT_WORDS) / len(lens), 2) if lens else 0.0,
        "share_long": round(sum(1 for x in lens if x >= LONG_WORDS) / len(lens), 2) if lens else 0.0,
        "flat_runs": len(runs),
        "flat_run_where": [doc.where(r["start"]) + " " + str(r["lengths"]) for r in runs[:5]],
        "para_cv": round(statistics.pstdev(para_lens) / statistics.mean(para_lens), 2)
        if len(para_lens) > 1 and statistics.mean(para_lens) else 0.0,
        "mattr": round(mattr(lemmas_of(all_words)) or 0.0, 3),
        "dash_per_1000": round(masked_unit.count("—") * k, 1),
        "textbf_per_1000": round(raw_unit.count("\\textbf") * k, 1),
        "items_per_1000": round(sum(1 for a in doc.item_offsets if unit.start <= a < unit.end) * k, 1),
        "weighted_per_1000": weighted,
        "total_per_1000": round((sum(by_cat.values()) + 2 * len(runs)) * k, 1),
        "density": density,
        "code_counts": dict(Counter(h["id"] for h in uh)),
        "repeated_openers": [(o, c) for o, c in openers.most_common(5) if c >= 3],
        "repeated_para_openers": [(o, c) for o, c in para_openers.most_common(5) if c >= 3],
    }


def hot_paragraphs(doc: Document, hits: List[dict], top: int) -> List[dict]:
    score: Dict[int, float] = defaultdict(float)
    codes: Dict[int, Counter] = defaultdict(Counter)
    for h in hits:
        if h["mode"] != "hit":
            continue
        score[h["paragraph"]] += h["weight"]
        codes[h["paragraph"]][h["id"]] += 1
    rows = []
    for pi, sc in score.items():
        p = doc.paragraphs[pi]
        n = max(len(p.words), 40)
        rows.append({
            "where": doc.where(p.start), "uid": doc.units[p.unit].uid,
            "score": round(sc / n * 100, 1), "codes": dict(codes[pi]),
            "snippet": doc.snippet(p.start, p.end),
        })
    rows.sort(key=lambda r: -r["score"])
    return rows[:top]


def outliers(units: List[dict]) -> List[str]:
    """Разделы, заметно отличающиеся от медианы работы."""
    big = [u for u in units if u["words"] >= MIN_WORDS_FOR_MEDIAN]
    if len(big) < 3:
        return []
    # (ключ, название, направление, во сколько раз, минимальная абсолютная разница)
    checks = [
        ("total_per_1000", "срабатываний на 1000 слов", "high", 1.6, 8.0),
        ("sent_cv", "вариативность длины предложений (CV)", "low", 1.35, 0.12),
        ("mattr", "лексическое разнообразие (MATTR)", "high", 1.08, 0.04),
        ("dash_per_1000", "тире на 1000 слов", "high", 1.8, 4.0),
        ("sent_mean", "средняя длина предложения", "high", 1.35, 4.0),
        ("para_cv", "вариативность длины абзацев (CV)", "low", 1.5, 0.2),
    ]
    out = []
    for key, name, direction, factor, min_diff in checks:
        med = statistics.median(u[key] for u in big)
        if not med:
            continue
        for u in big:
            v = u[key]
            if abs(v - med) < min_diff:
                continue
            if direction == "high" and v >= med * factor:
                out.append(f"{u['uid']} «{u['title']}»: {name} = {v} при медиане {round(med, 2)} "
                           f"(выше в {round(v / med, 1)} раза)")
            if direction == "low" and v and v * factor <= med:
                out.append(f"{u['uid']} «{u['title']}»: {name} = {v} при медиане {round(med, 2)} "
                           f"(ниже в {round(med / v, 1)} раза)")
    return out


CORPUS_CHECKS = [
    # ключ, название, сторона, где начинается подозрительная зона
    ("total_per_1000", "срабатываний на 1000 слов", "high"),
    ("sent_cv", "вариативность длины предложений (CV)", "low"),
    ("para_cv", "вариативность длины абзацев (CV)", "low"),
    ("mattr", "лексическое разнообразие (MATTR)", "high"),
    ("sent_mean", "средняя длина предложения", "high"),
]


def load_corpus(path: Optional[str] = None) -> Optional[dict]:
    path = path or os.path.join(HERE, "corpus_baseline.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def corpus_flags(units: List[dict], corpus: Optional[dict]) -> List[dict]:
    """Где раздел выходит за диапазон p10–p90 человеческого корпуса."""
    if not corpus:
        return []
    out = []
    um, cm = corpus["units_metrics"], corpus["codes_per_1000"]
    for u in units:
        if u["words"] < MIN_WORDS_FOR_MEDIAN or u["uid"] == "CH00":
            continue
        notes = []
        for key, name, side in CORPUS_CHECKS:
            ref, v = um.get(key), u[key]
            if not ref:
                continue
            if side == "high" and v > ref["p90"]:
                notes.append(f"{name} {v} — выше, чем у 90 % человеческих разделов (p90 = {ref['p90']})")
            if side == "low" and v < ref["p10"]:
                notes.append(f"{name} {v} — ниже, чем у 90 % человеческих разделов (p10 = {ref['p10']})")
        k = 1000 / u["words"]
        for code, cnt in sorted(u["code_counts"].items()):
            ref = cm.get(code)
            rate = cnt * k
            if ref and cnt >= 2 and rate > max(2 * ref["p90"], 0.5):
                notes.append(f"{code}: {round(rate, 1)} на 1000 слов при p90 корпуса {ref['p90']}")
        if notes:
            out.append({"uid": u["uid"], "title": u["title"], "notes": notes})
    return out


def analyze(path: str, lex: dict, unit_query: Optional[str] = None, top: int = 10,
            corpus: Optional[dict] = None) -> dict:
    doc = Document(path)
    hits = collect_hits(doc, lex)
    all_units = [unit_metrics(doc, u, hits, lex) for u in doc.units]
    selected = {u.uid for u in doc.find_units(unit_query)}
    units = [m for m in all_units if m["uid"] in selected]
    sel_hits = [h for h in hits if doc.units[h["unit"]].uid in selected]
    by_code: Dict[str, dict] = {}
    for h in sel_hits:
        e = by_code.setdefault(h["id"], {"id": h["id"], "name": h["name"], "risk": h["risk"],
                                         "count": 0, "where": []})
        e["count"] += 1
        e["where"].append(f"{h['where']} «{h['match']}»")
    total_words = sum(u["words"] for u in all_units) or 1
    return {
        "main": doc.main_path, "root": doc.root,
        "files": [os.path.relpath(f, doc.root) for f in doc.files],
        "warnings": doc.warnings, "lemmatizer": lemma_backend(),
        "total_words": total_words,
        "units": units, "all_units": all_units,
        "outliers": outliers(all_units),
        "corpus": {k: corpus[k] for k in ("label", "works", "units", "words")} if corpus else None,
        "corpus_flags": corpus_flags(units, corpus),
        "hot_paragraphs": hot_paragraphs(doc, sel_hits, top),
        "codes": sorted(by_code.values(), key=lambda e: (-{"high": 3, "medium": 2, "low": 1}[e["risk"]],
                                                         -e["count"])),
        "hits": [{k: v for k, v in h.items() if k != "offset"} for h in sel_hits],
    }


# --------------------------------------------------------------------------
# Вывод
# --------------------------------------------------------------------------

def _mark(value: float, median: float, higher_is_worse: bool = True, min_diff: float = 0.0) -> str:
    if not median or not value or abs(value - median) < min_diff:
        return ""
    ratio = value / median if higher_is_worse else median / value
    return " 🔴" if ratio >= 2 else " 🟡" if ratio >= 1.4 else ""


def to_markdown(res: dict, details: bool, baseline: Optional[dict]) -> str:
    L: List[str] = []
    L.append(f"# Анализ текста: `{os.path.relpath(res['main'], os.getcwd())}`\n")
    L.append(f"Файлов: {len(res['files'])} ({', '.join(res['files'])}). "
             f"Слов прозы: {res['total_words']}. Лемматизация: {res['lemmatizer']}.\n")
    if res["warnings"]:
        L.append("**Предупреждения разбора:**\n")
        L += [f"- {w}" for w in res["warnings"]]
        L.append("")
    units = res["units"]

    L.append("## Структура\n")
    L.append("| ID | Раздел | Начало | Слов | Абзацев | Предл. | Формул | \\cite | Рис./табл. |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for u in units:
        L.append(f"| {u['uid']} | {u['title']} | `{u['where']}` | {u['words']} | {u['paragraphs']} | "
                 f"{u['sentences']} | {u['formulas']} | {u['cites']} | {u['floats']} |")

    big = [u for u in res["all_units"] if u["words"] >= MIN_WORDS_FOR_MEDIAN] or res["all_units"]

    def med(key):
        vals = [u[key] for u in big]
        return statistics.median(vals) if vals else 0

    L.append("\n## Ритм и лексика\n")
    L.append("Длина предложения — в словах. CV = σ / среднее. Плоская серия — ≥ 4 предложения "
             "подряд почти одной длины. MATTR — разнообразие лемм в окне 300 слов. "
             "Метки 🟡/🔴 — отклонение от медианы работы, а не абсолютный порог.\n")
    L.append("| ID | Ср. длина | σ | CV | Коротких ≤8 | Длинных ≥40 | Плоских серий | CV абзацев | MATTR | Тире/1000 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for u in units:
        L.append(f"| {u['uid']} | {u['sent_mean']} | {u['sent_std']} | {u['sent_cv']}"
                 f"{_mark(u['sent_cv'], med('sent_cv'), False, 0.12)} | {int(u['share_short'] * 100)}% | "
                 f"{int(u['share_long'] * 100)}% | {u['flat_runs']} | {u['para_cv']} | {u['mattr']}"
                 f" | "
                 f"{u['dash_per_1000']}{_mark(u['dash_per_1000'], med('dash_per_1000'), True, 4.0)} |")

    L.append("\n## Тепловая карта паттернов\n")
    L.append("Взвешенные срабатывания на 1000 слов (высокий риск = 3, средний = 2, низкий = 1). "
             "Категории: " + ", ".join(f"{c} — {n}" for c, n in CATEGORY_NAMES.items()) + ".\n")
    L.append("| ID | " + " | ".join(CATEGORIES) + " | Всего |")
    L.append("|---|" + "---|" * (len(CATEGORIES) + 1))
    tot_med = med("total_per_1000")
    for u in units:
        cells = " | ".join(str(u["weighted_per_1000"][c]) for c in CATEGORIES)
        L.append(f"| {u['uid']} | {cells} | {u['total_per_1000']}{_mark(u['total_per_1000'], tot_med, True, 8.0)} |")

    dens = [(u["uid"], d) for u in units for d in u["density"].values() if d["count"]]
    if dens:
        L.append("\n## Плотность\n")
        for uid, d in dens:
            flag = " — выше ориентира" if d["warn"] else ""
            L.append(f"- {uid}: {d['name']} — {d['count']} ({d['per_1000']} на 1000 слов){flag}")

    if res.get("corpus"):
        c = res["corpus"]
        L.append("\n## Сравнение с корпусом человеческих работ\n")
        L.append(f"Эталон: {c['label']} — {c['works']} работ, {c['units']} разделов, {c['words']} слов. "
                 "Выход за диапазон — повод перечитать раздел, а не доказательство ИИ.\n")
        if res["corpus_flags"]:
            for f in res["corpus_flags"]:
                L.append(f"- **{f['uid']}** «{f['title']}»:")
                L += [f"  - {n}" for n in f["notes"]]
        else:
            L.append("Все разделы от 300 слов в пределах диапазона корпуса.")

    if res["outliers"]:
        L.append("\n## Отклонения от медианы работы\n")
        L.append("Разделы, которые статистически отличаются от остального текста. "
                 "Проверять их первыми.\n")
        L += [f"- {o}" for o in res["outliers"]]

    if res["hot_paragraphs"]:
        L.append("\n## Горячие абзацы\n")
        L.append("Оценка = взвешенные срабатывания на 100 слов абзаца.\n")
        for i, r in enumerate(res["hot_paragraphs"], 1):
            codes = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in r["codes"].items())
            L.append(f"{i}. `{r['where']}` [{r['uid']}] — {r['score']} — {codes}  \n   «{r['snippet']}»")

    if res["codes"]:
        L.append("\n## Срабатывания по кодам\n")
        L.append("| Код | Паттерн | Риск | Кол-во | Места |")
        L.append("|---|---|---|---|---|")
        for e in res["codes"]:
            wh = e["where"] if details else e["where"][:4]
            more = "" if details or len(e["where"]) <= 4 else f" … ещё {len(e['where']) - 4}"
            L.append(f"| {e['id']} | {e['name']} | {e['risk']} | {e['count']} | "
                     + "; ".join(f"`{w}`" for w in wh).replace("|", "\\|") + more + " |")

    rep = [(u["uid"], u["repeated_para_openers"], u["repeated_openers"]) for u in units]
    rep = [r for r in rep if r[1] or r[2]]
    if rep:
        L.append("\n## Повторяющиеся зачины\n")
        for uid, para, sent in rep:
            if para:
                L.append(f"- {uid}, начала абзацев: " + ", ".join(f"«{o}…» ×{c}" for o, c in para))
            if sent:
                L.append(f"- {uid}, начала предложений: " + ", ".join(f"«{o}…» ×{c}" for o, c in sent))

    flat = [(u["uid"], u["flat_run_where"]) for u in units if u["flat_run_where"]]
    if flat and details:
        L.append("\n## Плоские серии (ST02)\n")
        for uid, items in flat:
            for it in items:
                L.append(f"- {uid}: `{it}`")

    if baseline:
        L.append("\n## Сравнение с исходником\n")
        L.append("| ID | Слов | CV длины | Плоских серий | MATTR | Срабатываний/1000 |")
        L.append("|---|---|---|---|---|---|")
        base = {u["uid"]: u for u in baseline["all_units"]}
        for u in units:
            b = base.get(u["uid"])
            if not b:
                L.append(f"| {u['uid']} | нет пары в исходнике | | | | |")
                continue

            def d(key, digits=2):
                return f"{b[key]} → {u[key]}"
            L.append(f"| {u['uid']} | {d('words')} | {d('sent_cv')} | {d('flat_runs')} | "
                     f"{d('mattr')} | {d('total_per_1000')} |")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main", help="главный .tex-файл (с \\begin{document}) или отдельный файл главы")
    ap.add_argument("--unit", help="раздел: номер (3, CH03) или часть названия")
    ap.add_argument("--top", type=int, default=10, help="сколько горячих абзацев показать")
    ap.add_argument("--details", action="store_true", help="все места срабатываний и плоские серии")
    ap.add_argument("--baseline", help="исходная версия главного файла для сравнения")
    ap.add_argument("--lexicon", help="другой файл справочника вместо lexicon_ru.json")
    ap.add_argument("--corpus", help="другой эталон вместо corpus_baseline.json (см. calibrate.py)")
    ap.add_argument("--no-corpus", action="store_true", help="не сравнивать с корпусом")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    ap.add_argument("--out", help="записать отчёт в файл")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.main):
        print(f"Файл не найден: {args.main}", file=sys.stderr)
        return 2
    lex = load_lexicon(args.lexicon)
    corpus = None if args.no_corpus else load_corpus(args.corpus)
    res = analyze(args.main, lex, args.unit, args.top, corpus)
    if args.unit and not res["units"]:
        print(f"Раздел «{args.unit}» не найден. Есть: "
              + ", ".join(f"{u['uid']} {u['title']}" for u in res["all_units"]), file=sys.stderr)
        return 2
    base = analyze(args.baseline, lex) if args.baseline else None
    if args.format == "json":
        if base:
            res["baseline_units"] = base["all_units"]
        out = json.dumps(res, ensure_ascii=False, indent=2)
    else:
        out = to_markdown(res, args.details, base)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out)
        print(f"Отчёт записан: {args.out}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
