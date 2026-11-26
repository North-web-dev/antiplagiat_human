#!/usr/bin/env python3
"""Проверка, что правка не повредила диссертацию.

Сравнивает исходную и отредактированную версии и ищет:
  ОШИБКИ (код возврата 1):
    * пропавшие \\cite-ключи, \\ref-цели, \\label-метки, формулы;
    * числа, которых нет нигде в исходной работе (возможная выдумка данных);
    * несбалансированные {…} и \\begin/\\end, остатки Markdown.
  ПРЕДУПРЕЖДЕНИЯ:
    * пропавшие или новые латинские термины и аббревиатуры;
    * усиление категоричности: меньше оговорок, больше «значительно», «впервые»;
    * сильно переписанные, новые и удалённые абзацы;
    * изменение объёма раздела больше чем на 15 %.

Примеры:
  python3 guard.py thesis_optimization/original/main.tex main.tex
  python3 guard.py original/main.tex main.tex --unit 3
  python3 guard.py original/main.tex main.tex --allow-rewrite   # режим работы по отчёту Антиплагиата
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texparse import Document, read_text, strip_comment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_RE = re.compile(r"(?<![\w.,ⓜⓡ])\d+(?:[.,]\d+)*(?![\w])")
LATIN_RE = re.compile(r"(?<![\w-])[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*")
LATIN_STOP = {"et", "al", "i", "e", "g", "vs", "cf", "etc", "of", "the", "and", "in", "on", "for",
              "to", "a", "an", "with", "by", "is", "are", "from"}


class Report:
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []
        self.units: List[dict] = []

    def err(self, msg: str):
        self.errors.append(msg)

    def warn(self, msg: str):
        self.warnings.append(msg)


def _norm_math(s: str) -> str:
    s = re.sub(r"\\label\s*\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:nonumber|notag)\b", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".,")


def _norm_num(s: str) -> str:
    return s.replace(".", ",")


def _in_spans(off: int, spans: List[Tuple[int, int]]) -> bool:
    return any(a <= off < b for a, b in spans)


class Extract:
    """Защищаемые элементы документа (или выбранных разделов)."""

    def __init__(self, doc: Document, spans: List[Tuple[int, int]], lex: dict):
        self.doc = doc
        inside = lambda off: _in_spans(off, spans)  # noqa: E731
        self.cites = [(o, k) for o, k in doc.cites if inside(o)]
        self.refs = [(o, k) for o, k in doc.refs if inside(o)]
        self.labels = [(o, k) for o, k in doc.labels if inside(o)]
        self.math = [(a, _norm_math(doc.raw[a:b])) for a, b in doc.math_spans if inside(a)]
        self.envs: List[Tuple[int, str]] = []
        for m in re.finditer(r"\\begin\s*\{([^}]+)\}", doc.raw):
            if inside(m.start()) and doc.body_start <= m.start() < doc.body_end:
                self.envs.append((m.start(), m.group(1)))
        self.numbers: List[Tuple[int, str]] = []
        self.latin: List[Tuple[int, str]] = []
        prose_text: List[str] = []
        for p in doc.paragraphs:
            if not inside(p.start):
                continue
            seg = doc.masked[p.start:p.end]
            prose_text.append(seg)
            for m in NUM_RE.finditer(seg):
                self.numbers.append((p.start + m.start(), _norm_num(m.group(0))))
            for m in LATIN_RE.finditer(seg):
                tok = m.group(0)
                if len(tok) >= 2 and tok.lower() not in LATIN_STOP:
                    self.latin.append((p.start + m.start(), tok))
        text = " ".join(" ".join(prose_text).split()).lower()
        g = lex["guard"]
        self.hedges = _count_terms(text, g["hedges"])
        self.intens = _count_terms(text, g["intensifiers"])
        self.novelty = _count_terms(text, g["novelty_claims"])


def _count_terms(text: str, terms: List[str]) -> Counter:
    c = Counter()
    for t in terms:
        pat = r"(?<![\w-])" + r"\s+".join(map(re.escape, t.lower().split()))
        n = len(re.findall(pat, text))
        if n:
            c[t] = n
    return c


def _ms_diff(a: List[Tuple[int, str]], b: List[Tuple[int, str]]):
    ca, cb = Counter(k for _, k in a), Counter(k for _, k in b)
    missing = {k: ca[k] - cb.get(k, 0) for k in ca if ca[k] > cb.get(k, 0)}
    added = {k: cb[k] - ca.get(k, 0) for k in cb if cb[k] > ca.get(k, 0)}
    return missing, added


def _where(doc: Document, items: List[Tuple[int, str]], key: str, limit: int = 3,
           other: Optional[Tuple[Document, List[Tuple[int, str]]]] = None) -> str:
    """Места вхождений key. Если задан other — только в разделах, где вхождений
    больше, чем в другой версии: так видно, где именно элемент пропал или появился."""
    occ = [o for o, k in items if k == key]
    if other is not None:
        odoc, oitems = other
        mine = Counter(doc.units[doc.unit_of(o)].uid for o in occ)
        theirs = Counter(odoc.units[odoc.unit_of(o)].uid for o, k in oitems if k == key)
        hot = {uid for uid in mine if mine[uid] > theirs.get(uid, 0)}
        if hot:
            occ = [o for o in occ if doc.units[doc.unit_of(o)].uid in hot]
    locs = [doc.where(o) for o in occ][:limit]
    return ", ".join(f"`{x}`" for x in locs)


def _short(s: str, n: int = 60) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# --------------------------------------------------------------------------
# Проверки
# --------------------------------------------------------------------------

def check_protected(o: Extract, e: Extract, orig_raw_body: str, rep: Report) -> None:
    def w_o(items_o, items_e, k, limit=3):
        return _where(o.doc, items_o, k, limit, (e.doc, items_e))

    def w_e(items_o, items_e, k, limit=3):
        return _where(e.doc, items_e, k, limit, (o.doc, items_o))

    for name, attr in (("\\cite", "cites"), ("\\ref", "refs"), ("\\label", "labels")):
        io, ie = getattr(o, attr), getattr(e, attr)
        missing, added = _ms_diff(io, ie)
        for k, n in missing.items():
            rep.err(f"Пропал {name}{{{k}}} ×{n} (было: {w_o(io, ie, k)})")
        for k, n in added.items():
            if name == "\\label":
                rep.err(f"Новая метка {name}{{{k}}} ×{n} ({w_e(io, ie, k)})")
            else:
                rep.warn(f"Новый {name}{{{k}}} ×{n} ({w_e(io, ie, k)}) — проверить, "
                         f"что источник действительно это утверждает")

    missing, added = _ms_diff(o.math, e.math)
    # Пары «удалена + добавлена» в одном разделе — это изменённая формула
    added_left = dict(added)
    for k, n in missing.items():
        uid = o.doc.units[o.doc.unit_of(next(off for off, kk in o.math if kk == k))].uid
        twin = next((k2 for k2 in added_left
                     if e.doc.units[e.doc.unit_of(next(off for off, kk in e.math if kk == k2))].uid == uid),
                    None)
        if twin is not None:
            added_left.pop(twin)
            rep.err(f"Изменена формула (было: {w_o(o.math, e.math, k, 1)}): «{_short(k)}» → «{_short(twin)}»")
        else:
            rep.err(f"Удалена формула «{_short(k)}» (было: {w_o(o.math, e.math, k, 1)})")
    for k, n in added_left.items():
        rep.warn(f"Новая формула «{_short(k)}» ({w_e(o.math, e.math, k, 1)})")

    missing, added = _ms_diff(o.envs, e.envs)
    for k, n in missing.items():
        rep.err(f"Пропало окружение {k} ×{n}")
    for k, n in added.items():
        rep.warn(f"Новое окружение {k} ×{n}")

    missing, added = _ms_diff(o.numbers, e.numbers)
    for k, n in missing.items():
        rep.err(f"Пропало число «{k}» ×{n} в прозе (было: {w_o(o.numbers, e.numbers, k)})")
    body_variants = orig_raw_body
    for k, n in added.items():
        variants = {k, k.replace(",", ".")}
        found = any(re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d])", body_variants) for v in variants)
        if found:
            rep.warn(f"Число «{k}» добавлено в прозу ({w_e(o.numbers, e.numbers, k)}); в исходнике оно есть "
                     f"в другом месте — проверить, что оно относится к тому же")
        else:
            rep.err(f"Новое число «{k}» ({w_e(o.numbers, e.numbers, k)}) отсутствует во всей исходной "
                    f"работе — возможна выдумка данных")

    missing, added = _ms_diff(o.latin, e.latin)
    if missing:
        rep.warn("Пропали латинские термины: " + ", ".join(
            f"{k} ×{n} ({w_o(o.latin, e.latin, k, 1)})" for k, n in sorted(missing.items())))
    if added:
        rep.warn("Новые латинские термины: " + ", ".join(
            f"{k} ×{n} ({w_e(o.latin, e.latin, k, 1)})" for k, n in sorted(added.items())))


def check_claims(o: Extract, e: Extract, rep: Report) -> None:
    ho, he = sum(o.hedges.values()), sum(e.hedges.values())
    if ho - he >= 2 and he < ho * 0.8:
        lost = {k: o.hedges[k] - e.hedges.get(k, 0) for k in o.hedges if o.hedges[k] > e.hedges.get(k, 0)}
        rep.warn(f"Оговорок стало меньше: {ho} → {he} ({', '.join(f'{k} −{v}' for k, v in lost.items())}). "
                 f"Проверить, не стали ли утверждения категоричнее исходных")
    grown = {k: e.intens[k] - o.intens.get(k, 0) for k in e.intens if e.intens[k] > o.intens.get(k, 0)}
    if grown:
        rep.warn("Новые усилители: " + ", ".join(f"«{k}» +{v}" for k, v in grown.items())
                 + ". Каждый должен опираться на данные работы")
    nov = {k: e.novelty[k] - o.novelty.get(k, 0) for k in e.novelty if e.novelty[k] > o.novelty.get(k, 0)}
    if nov:
        rep.warn("Новые заявления о новизне: " + ", ".join(f"«{k}» +{v}" for k, v in nov.items())
                 + ". Допустимы только если автор это подтверждает")


def syntax_issues(doc: Document, lex: dict) -> List[Tuple[tuple, str]]:
    """Список (ключ, сообщение). Ключ без номера строки — для сравнения версий."""
    issues: List[Tuple[tuple, str]] = []
    for path in doc.files:
        rel = os.path.relpath(path, doc.root)
        depth = 0
        open_lines: List[int] = []
        first_neg = None
        stack: List[Tuple[str, int]] = []
        in_verb = None
        for i, line in enumerate(read_text(path).splitlines(), 1):
            code = strip_comment(line)
            if in_verb:
                if re.search(r"\\end\s*\{" + re.escape(in_verb) + r"\}", code):
                    in_verb = None
                continue
            vm = re.search(r"\\begin\s*\{(verbatim\*?|Verbatim|lstlisting|minted|comment)\}", code)
            if vm and not re.search(r"\\end\s*\{" + re.escape(vm.group(1)) + r"\}", code):
                in_verb = vm.group(1)
                continue
            clean = re.sub(r"\\[{}\\]", "", code)
            for ch in clean:
                if ch == "{":
                    depth += 1
                    open_lines.append(i)
                elif ch == "}":
                    depth -= 1
                    if open_lines:
                        open_lines.pop()
                    if depth < 0 and first_neg is None:
                        first_neg = i
            for m in re.finditer(r"\\(begin|end)\s*\{([^}]+)\}", code):
                if m.group(1) == "begin":
                    stack.append((m.group(2), i))
                elif stack and stack[-1][0] == m.group(2):
                    stack.pop()
                else:
                    opened = f"{stack[-1][0]} (строка {stack[-1][1]})" if stack else "ничего"
                    issues.append(((rel, "end", m.group(2)),
                                   f"`{rel}:{i}`: \\end{{{m.group(2)}}} закрывает {opened}"))
                    if stack:
                        stack.pop()
        if first_neg is not None:
            issues.append(((rel, "brace-extra"), f"`{rel}:{first_neg}`: лишняя «}}»"))
        elif depth > 0:
            where = ", ".join(str(x) for x in open_lines[:5])
            issues.append(((rel, "brace-open"),
                           f"`{rel}`: не закрыто фигурных скобок: {depth} (открыты в строках {where})"))
        for env, ln in stack:
            issues.append(((rel, "begin", env), f"`{rel}:{ln}`: \\begin{{{env}}} без \\end"))
    md = [p for p in lex["patterns"] if p["id"] == "S05"]
    for p in doc.paragraphs:
        seg = doc.masked[p.start:p.end]
        for pat in md:
            for rx in pat["regex"]:
                for m in re.finditer(rx, seg):
                    issues.append((("markdown", m.group(0)), f"`{doc.where(p.start + m.start())}`: "
                                                  f"остаток Markdown «{_short(m.group(0), 30)}»"))
    return issues


def check_syntax(od: Document, ed: Document, rep: Report, lex: dict) -> None:
    """Сообщить только о проблемах, которых не было в исходнике."""
    before = Counter(k for k, _ in syntax_issues(od, lex))
    seen: Counter = Counter()
    for key, msg in syntax_issues(ed, lex):
        seen[key] += 1
        if seen[key] > before.get(key, 0):
            rep.err(msg)
        else:
            rep.info.append("было и в исходнике: " + msg)


def _tokens(p) -> List[str]:
    return [w.lower() for w in p.words]


def _best_match(tokens: List[str], pool: List[List[str]]) -> Tuple[float, int]:
    if not pool:
        return 0.0, -1
    st = set(tokens)
    scored = []
    for i, t in enumerate(pool):
        u = st | set(t)
        scored.append((len(st & set(t)) / len(u) if u else 0.0, i))
    scored.sort(reverse=True)
    best, best_i = 0.0, -1
    for _, i in scored[:3]:
        r = SequenceMatcher(None, pool[i], tokens, autojunk=False).ratio()
        if r > best:
            best, best_i = r, i
    return best, best_i


def check_units(od: Document, ed: Document, ou: list, eu: list, rep: Report,
                allow_rewrite: bool, threshold: float) -> None:
    pairs = []
    if len(ou) == len(eu):
        pairs = list(zip(ou, eu))
    else:
        rep.warn(f"Число разделов изменилось: {len(ou)} → {len(eu)}. Сравнение по названиям")
        by_title = {u.title: u for u in eu}
        for u in ou:
            if u.title in by_title:
                pairs.append((u, by_title[u.title]))
            else:
                rep.warn(f"Раздел «{u.title}» не найден в правке")
    for uo, ue in pairs:
        if uo.title != ue.title:
            rep.warn(f"{uo.uid}: заголовок изменён «{uo.title}» → «{ue.title}»")
        po = [p for p in uo.paragraphs]
        pe = [p for p in ue.paragraphs]
        to = [_tokens(p) for p in po]
        te = [_tokens(p) for p in pe]
        wo, we = sum(len(t) for t in to), sum(len(t) for t in te)
        changed = heavy = new = 0
        for p, t in zip(pe, te):
            r, _ = _best_match(t, to)
            if r < 0.999:
                changed += 1
            if r < 0.2:
                new += 1
                rep.warn(f"`{ed.where(p.start)}`: новый абзац ({len(t)} слов) — не добавлено ли содержание? "
                         f"«{ed.snippet(p.start, p.end, 90)}»")
            elif r < threshold and not allow_rewrite:
                heavy += 1
                rep.warn(f"`{ed.where(p.start)}`: абзац переписан сильно (сходство {r:.2f}) — "
                         f"нарушение минимального вмешательства? «{ed.snippet(p.start, p.end, 90)}»")
        deleted = 0
        for p, t in zip(po, to):
            r, _ = _best_match(t, te)
            if r < 0.2:
                deleted += 1
                rep.warn(f"`{od.where(p.start)}` (исходник): абзац исчез — «{od.snippet(p.start, p.end, 90)}»")
        delta = (we - wo) / wo * 100 if wo else 0.0
        if abs(delta) > 15:
            rep.warn(f"{uo.uid} «{uo.title}»: объём изменился на {delta:+.0f}% ({wo} → {we} слов)")
        sim = SequenceMatcher(None, [w for t in to for w in t], [w for t in te for w in t],
                              autojunk=False).quick_ratio() if wo and we else 0.0
        rep.units.append({"uid": uo.uid, "title": uo.title, "words_before": wo, "words_after": we,
                          "delta_pct": round(delta, 1), "paragraphs": len(pe), "changed": changed,
                          "heavy": heavy, "new": new, "deleted": deleted, "similarity": round(sim, 2)})


def run(orig: str, edited: str, unit: Optional[str], allow_rewrite: bool,
        threshold: float, lex: dict) -> Report:
    rep = Report()
    od, ed = Document(orig), Document(edited)
    for w in od.warnings:
        rep.info.append("исходник: " + w)
    for w in ed.warnings:
        rep.info.append("правка: " + w)
    ou, eu = od.find_units(unit), ed.find_units(unit)
    if unit and (not ou or not eu):
        rep.err(f"Раздел «{unit}» не найден в одной из версий")
        return rep
    o = Extract(od, [(u.start, u.end) for u in ou] if unit else [(0, len(od.raw))], lex)
    e = Extract(ed, [(u.start, u.end) for u in eu] if unit else [(0, len(ed.raw))], lex)
    check_protected(o, e, od.raw[od.body_start:od.body_end], rep)
    check_claims(o, e, rep)
    check_syntax(od, ed, rep, lex)
    check_units(od, ed, ou, eu, rep, allow_rewrite, threshold)
    return rep


def to_markdown(rep: Report, orig: str, edited: str) -> str:
    L = [f"# Проверка правки: `{edited}` против `{orig}`\n"]
    verdict = "❌ есть ошибки — правку нельзя принимать как есть" if rep.errors else (
        "⚠️ ошибок нет, есть предупреждения — просмотреть" if rep.warnings else "✅ замечаний нет")
    L.append(f"**Итог:** {verdict}. Ошибок: {len(rep.errors)}, предупреждений: {len(rep.warnings)}.\n")
    if rep.units:
        L.append("| ID | Раздел | Слов до → после | Δ | Абзацев изменено | Сильно переписано | Новых | Удалено |")
        L.append("|---|---|---|---|---|---|---|---|")
        for u in rep.units:
            L.append(f"| {u['uid']} | {u['title']} | {u['words_before']} → {u['words_after']} | "
                     f"{u['delta_pct']:+.0f}% | {u['changed']}/{u['paragraphs']} | {u['heavy']} | "
                     f"{u['new']} | {u['deleted']} |")
        L.append("")
    if rep.errors:
        L.append("## Ошибки\n")
        L += [f"- {x}" for x in rep.errors]
        L.append("")
    if rep.warnings:
        L.append("## Предупреждения\n")
        L += [f"- {x}" for x in rep.warnings]
        L.append("")
    if rep.info:
        L.append("## Сведения\n")
        L += [f"- {x}" for x in rep.info]
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", help="главный .tex исходной версии (снимок)")
    ap.add_argument("edited", help="главный .tex отредактированной версии")
    ap.add_argument("--unit", help="проверить только раздел: номер (3, CH03) или часть названия")
    ap.add_argument("--allow-rewrite", action="store_true",
                    help="не предупреждать о сильно переписанных абзацах (работа по отчёту Антиплагиата)")
    ap.add_argument("--rewrite-threshold", type=float, default=0.5,
                    help="сходство абзаца ниже порога считается сильной переработкой (по умолчанию 0.5)")
    ap.add_argument("--strict", action="store_true", help="код возврата 1 и при предупреждениях")
    ap.add_argument("--lexicon", help="другой файл справочника")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args(argv)
    for p in (args.original, args.edited):
        if not os.path.isfile(p):
            print(f"Файл не найден: {p}", file=sys.stderr)
            return 2
    with open(args.lexicon or os.path.join(HERE, "lexicon_ru.json"), encoding="utf-8") as fh:
        lex = json.load(fh)
    rep = run(args.original, args.edited, args.unit, args.allow_rewrite, args.rewrite_threshold, lex)
    if args.format == "json":
        print(json.dumps({"errors": rep.errors, "warnings": rep.warnings, "info": rep.info,
                          "units": rep.units}, ensure_ascii=False, indent=2))
    else:
        print(to_markdown(rep, args.original, args.edited))
    if rep.errors or (args.strict and rep.warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
