#!/usr/bin/env python3
"""Эталон по корпусу человеческих работ: сколько срабатываний паттернов дают
диссертации, написанные без ИИ.

  python3 calibrate.py DIR [DIR ...]            # таблица в Markdown
  python3 calibrate.py DIR ... --write          # записать эталон в corpus_baseline.json

В каждом каталоге ищется главный .tex (есть \\begin{document}, не beamer, больше
всего прозы). Учитываются только разделы от 300 слов, кроме «До первого раздела».

Эталон нужен, чтобы analyze.py сравнивал раздел не только с остальной работой,
но и с типичным человеческим текстом. Для честного эталона берите работы,
написанные до появления массовых LLM (до конца 2022 года), лучше — своего вуза.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402
from texparse import read_text  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT_KEYS = ["total_per_1000", "sent_mean", "sent_cv", "mattr", "dash_per_1000", "para_cv"]


def find_main(path: str) -> Optional[str]:
    if os.path.isfile(path):
        return path
    best, best_words = None, 0
    for root, _, files in os.walk(path):
        if ".git" in root:
            continue
        for f in files:
            if not f.endswith(".tex"):
                continue
            p = os.path.join(root, f)
            try:
                s = read_text(p)
            except OSError:
                continue
            if "\\begin{document}" not in s or re.search(r"\\documentclass(\[[^\]]*\])?\{beamer\}", s):
                continue
            try:
                res = analyze.analyze(p, LEX)
            except Exception as exc:  # noqa: BLE001
                print(f"пропуск {p}: {exc}", file=sys.stderr)
                continue
            if res["total_words"] > best_words:
                best, best_words = p, res["total_words"]
    return best


def pct(vals: List[float], q: float) -> float:
    vals = sorted(vals)
    if not vals:
        return 0.0
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="каталоги с работами или главные .tex-файлы")
    ap.add_argument("--write", action="store_true", help="записать эталон в corpus_baseline.json")
    ap.add_argument("--label", default="", help="описание корпуса для справочника")
    args = ap.parse_args(argv)

    per_code: Dict[str, List[float]] = defaultdict(list)
    unit_vals: Dict[str, List[float]] = defaultdict(list)
    used = []
    total_words = 0
    for path in args.paths:
        main_tex = find_main(path)
        if not main_tex:
            print(f"нет главного файла: {path}", file=sys.stderr)
            continue
        res = analyze.analyze(main_tex, LEX)
        units = [u for u in res["all_units"] if u["words"] >= 300 and u["uid"] != "CH00"]
        uids = {u["uid"] for u in units}
        words = sum(u["words"] for u in units)
        if words < 1000:
            print(f"мало текста ({words} слов): {main_tex}", file=sys.stderr)
            continue
        used.append((os.path.relpath(main_tex), words, len(units)))
        total_words += words
        counts: Dict[str, int] = defaultdict(int)
        for h in res["hits"]:
            if res["all_units"][h["unit"]]["uid"] in uids:
                counts[h["id"]] += 1
        for code in {p["id"] for p in LEX["patterns"]} | {g["id"] for g in LEX["synonym_groups"]} | {"S03"}:
            per_code[code].append(counts.get(code, 0) / words * 1000)
        for u in units:
            for k in UNIT_KEYS:
                unit_vals[k].append(u[k])

    if not used:
        print("Корпус пуст", file=sys.stderr)
        return 1
    baseline = {
        "label": args.label, "works": len(used), "units": len(unit_vals["sent_mean"]),
        "words": total_words,
        "codes_per_1000": {c: {"median": pct(v, 0.5), "p90": pct(v, 0.9)} for c, v in sorted(per_code.items())},
        "units_metrics": {k: {"p10": pct(v, 0.1), "median": pct(v, 0.5), "p90": pct(v, 0.9)}
                          for k, v in unit_vals.items()},
    }
    print(f"# Эталон по корпусу: {len(used)} работ, {baseline['units']} разделов, {total_words} слов\n")
    print("| Работа | Слов | Разделов |\n|---|---|---|")
    for p, w, n in used:
        print(f"| `{p}` | {w} | {n} |")
    print("\n| Код | Медиана на 1000 слов | 90-й перцентиль |\n|---|---|---|")
    for c, v in baseline["codes_per_1000"].items():
        print(f"| {c} | {v['median']} | {v['p90']} |")
    print("\n| Метрика раздела | p10 | Медиана | p90 |\n|---|---|---|---|")
    for k, v in baseline["units_metrics"].items():
        print(f"| {k} | {v['p10']} | {v['median']} | {v['p90']} |")
    if args.write:
        path = os.path.join(HERE, "corpus_baseline.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(baseline, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print(f"\nЭталон записан в {path}")
    return 0


LEX = analyze.load_lexicon()

if __name__ == "__main__":
    sys.exit(main())
