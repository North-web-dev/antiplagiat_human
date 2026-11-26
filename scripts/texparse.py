#!/usr/bin/env python3
"""Разбор LaTeX-диссертации для analyze.py и guard.py.

Что делает модуль:
  * подставляет \\input / \\include / \\subfile (относительно главного файла);
  * убирает комментарии и преамбулу;
  * строит «маскированный» текст: только проза, формулы заменены на знак ⓜ,
    ссылки \\ref — на ⓡ, команды и окружения без прозы — на пробелы;
  * делит текст на разделы (главы), абзацы и предложения.

Маскирование сохраняет длину текста: каждый символ стоит на той же позиции,
что и в исходнике. Поэтому любое смещение в маскированном тексте указывает
точный файл и номер строки исходника.

Только стандартная библиотека Python 3.8+. Если установлен pymorphy3
(или pymorphy2), леммы берутся из него, иначе используется простой стеммер.
"""
from __future__ import annotations

import bisect
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MATH_TOKEN = "ⓜ"
REF_TOKEN = "ⓡ"

WORD_RE = re.compile(r"ⓜ|ⓡ|[^\W\d_]+(?:[-'’][^\W\d_]+)*|\d+(?:[.,]\d+)*")
LETTER_RE = re.compile(r"[^\W\d_]")


# --------------------------------------------------------------------------
# Чтение файлов
# --------------------------------------------------------------------------

def read_text(path: str) -> str:
    with open(path, "rb") as fh:
        data = fh.read()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def strip_comment(line: str) -> str:
    """Заменить комментарий (% … до конца строки) пробелами той же длины."""
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "%":
            return line[:i] + " " * (n - i)
        i += 1
    return line


INCLUDE_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")


def _load(main_path: str):
    main_path = os.path.abspath(main_path)
    root = os.path.dirname(main_path)
    lines: List[str] = []
    origins: List[Tuple[str, int]] = []
    blank: List[bool] = []
    files: List[str] = []
    warnings: List[str] = []

    def resolve(name: str, cur_dir: str) -> Optional[str]:
        name = name.strip()
        for base in (root, cur_dir):
            p = os.path.normpath(os.path.join(base, name))
            for cand in (p, p + ".tex"):
                if os.path.isfile(cand):
                    return cand
        return None

    def expand(path: str, stack: Tuple[str, ...]) -> None:
        if path in stack:
            warnings.append(f"циклическое включение пропущено: {path}")
            return
        files.append(path)
        cur_dir = os.path.dirname(path)
        for i, src in enumerate(read_text(path).splitlines(), 1):
            code = strip_comment(src)
            pos = 0
            for m in INCLUDE_RE.finditer(code):
                target = resolve(m.group(1), cur_dir)
                if target is None:
                    warnings.append(
                        f"{os.path.relpath(path, root)}:{i}: не найден файл «{m.group(1)}»")
                    continue
                lines.append(code[pos:m.start()])
                origins.append((path, i))
                blank.append(False)
                expand(target, stack + (path,))
                pos = m.end()
            lines.append(code[pos:])
            origins.append((path, i))
            blank.append(not src.strip())

    expand(main_path, ())
    return root, lines, origins, blank, files, warnings


# --------------------------------------------------------------------------
# Вспомогательные функции для разбора скобок
# --------------------------------------------------------------------------

def match_brace(s: str, i: int) -> int:
    """s[i] == '{'. Вернуть индекс парной '}' или -1."""
    depth, n = 0, len(s)
    j = i
    while j < n:
        ch = s[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def skip_ws(s: str, i: int, same_line: bool = False) -> int:
    n = len(s)
    chars = " \t" if same_line else " \t\r\n"
    while i < n and s[i] in chars:
        i += 1
    return i


def consume_args(s: str, i: int, max_groups: int = 9, same_line: bool = False) -> int:
    """Пропустить подряд идущие [..] и {..} после команды. Вернуть новую позицию.
    same_line=True — не переходить на следующую строку (для \\begin{...})."""
    count = 0
    while count < max_groups:
        j = skip_ws(s, i, same_line)
        if j < len(s) and s[j] == "[":
            k = s.find("]", j)
            if k == -1:
                break
            i = k + 1
        elif j < len(s) and s[j] == "{":
            k = match_brace(s, j)
            if k == -1:
                break
            i = k + 1
        else:
            break
        count += 1
    return i


# --------------------------------------------------------------------------
# Стемминг / лемматизация
# --------------------------------------------------------------------------

_MORPH = None
_MORPH_TRIED = False
_LEMMA_CACHE: Dict[str, str] = {}

_RU_SUFFIXES = sorted(
    """иями ями ами ией иях ях ах ов ев ей ий ый ой ая яя ое ее ые ие ую юю ого его
    ому ему ым им ых их ыми ими ом ем ам ям ию ия иться ться ется ются ется ешь ит ят
    ет ют ал ала али ало ил ила или ило ен ена ено ены ость ости остью ировать ирует
    ируют ирован ирована ировано ированы а я о е ы и у ю ь""".split(),
    key=len, reverse=True)


def _get_morph():
    global _MORPH, _MORPH_TRIED
    if not _MORPH_TRIED:
        _MORPH_TRIED = True
        for mod in ("pymorphy3", "pymorphy2"):
            try:
                _MORPH = __import__(mod).MorphAnalyzer()
                break
            except Exception:  # noqa: BLE001 — модуль необязательный
                continue
    return _MORPH


def lemma(word: str) -> str:
    w = word.lower().replace("ё", "е")
    cached = _LEMMA_CACHE.get(w)
    if cached is not None:
        return cached
    morph = _get_morph()
    if morph is not None and re.fullmatch(r"[а-я-]+", w):
        res = morph.parse(w)[0].normal_form
    elif re.fullmatch(r"[а-я-]+", w) and len(w) > 4:
        res = w
        for suf in _RU_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                res = w[: -len(suf)]
                break
    else:
        res = w
    _LEMMA_CACHE[w] = res
    return res


def lemma_backend() -> str:
    m = _get_morph()
    return type(m).__module__.split(".")[0] if m is not None else "встроенный стеммер"


# --------------------------------------------------------------------------
# Структуры данных
# --------------------------------------------------------------------------

@dataclass
class Heading:
    level: str          # chapter / section / … / abstract
    title: str
    start: int
    end: int


@dataclass
class Sentence:
    start: int
    end: int
    text: str           # маскированный текст, пробелы схлопнуты
    words: List[str]


@dataclass
class Paragraph:
    start: int
    end: int
    kind: str           # prose / list / caption
    unit: int
    sentences: List[Sentence] = field(default_factory=list)

    @property
    def words(self) -> List[str]:
        out: List[str] = []
        for s in self.sentences:
            out.extend(s.words)
        return out


@dataclass
class Unit:
    index: int
    uid: str
    title: str
    level: str
    start: int
    end: int
    paragraphs: List[Paragraph] = field(default_factory=list)
    subheadings: List[Heading] = field(default_factory=list)


LEVELS = ["part", "chapter", "section", "subsection", "subsubsection", "paragraph", "subparagraph"]

VERBATIM_ENVS = ("verbatim", "Verbatim", "lstlisting", "minted", "comment", "filecontents",
                 "algorithm", "algorithmic", "algorithm2e", "tikzpicture", "forest",
                 "thebibliography", "pgfpicture", "circuitikz")
FLOAT_ENVS = ("figure", "table", "wrapfigure", "wraptable", "sidewaysfigure",
              "sidewaystable", "longtable", "subfigure")
TABULAR_ENVS = ("tabular", "tabularx", "tabulary", "array", "tblr", "longtblr")
MATH_ENVS = ("equation", "align", "gather", "multline", "eqnarray", "displaymath", "math",
             "flalign", "alignat", "dmath", "dgroup")
LIST_ENVS = ("itemize", "enumerate", "description", "compactitem", "compactenum", "enumerate*")
ENV_WITH_ARG = ("minipage", "multicols", "adjustbox", "wrapfigure", "wraptable")

DROP_CMDS = (
    "vspace", "hspace", "includegraphics", "bibliography", "bibliographystyle",
    "addcontentsline", "setcounter", "addtocounter", "setlength", "addtolength",
    "newcommand", "renewcommand", "providecommand", "DeclareMathOperator", "index",
    "nocite", "hypersetup", "pagestyle", "thispagestyle", "printbibliography",
    "addbibresource", "captionsetup", "newpage", "clearpage", "cleardoublepage",
    "maketitle", "tableofcontents", "listoffigures", "listoftables", "noindent",
    "indent", "linebreak", "pagebreak", "nopagebreak", "selectlanguage", "phantom",
    "vphantom", "hphantom", "color", "newtheorem", "theoremstyle", "graphicspath",
    "centering", "raggedright", "raggedleft", "medskip", "smallskip", "bigskip",
    "vfill", "hfill", "newline", "def", "let", "makeatletter", "makeatother",
    "appendix", "frontmatter", "mainmatter", "backmatter", "glsaddall", "printglossaries",
    "printnomenclature", "nomenclature", "acrodef", "newacronym", "newglossaryentry",
    "includepdf", "includesvg", "includestandalone", "lstinputlisting", "inputminted",
    "FloatBarrier", "hyphenation", "allowbreak", "sloppy", "fussy", "enlargethispage",
    "fontsize", "rule", "linespread", "setstretch", "kern", "hskip", "vskip", "geometry",
    "newgeometry", "titleformat", "titlespacing", "newenvironment", "renewenvironment",
    "setlist", "renewcaptionname", "addto", "pdfbookmark", "bookmark",
)
FIRST_ARG_DROP = ("foreignlanguage", "textcolor", "colorbox", "href", "raisebox", "scalebox",
                  "resizebox", "otherlanguage", "parbox", "hyperlink", "hypertarget")


class _Buf:
    def __init__(self, s: str):
        self.c = list(s)

    def blank(self, a: int, b: int) -> None:
        c = self.c
        for i in range(max(a, 0), min(b, len(c))):
            if c[i] != "\n":
                c[i] = " "

    def put(self, a: int, s: str) -> None:
        for k, ch in enumerate(s):
            if self.c[a + k] != "\n":
                self.c[a + k] = ch

    def text(self) -> str:
        return "".join(self.c)


# --------------------------------------------------------------------------
# Документ
# --------------------------------------------------------------------------

ABBREV_NOBREAK = {
    "рис", "табл", "гл", "разд", "см", "ср", "с", "стр", "г", "гг", "в", "вв", "им",
    "проф", "акад", "доц", "напр", "ок", "т", "ст", "п", "пп", "ч", "кн", "вып", "изд",
    "fig", "figs", "eq", "eqs", "ref", "refs", "no", "vol", "pp", "p", "al", "vs",
    "cf", "e", "i", "sec", "ch", "approx", "resp",
}
SENT_END_RE = re.compile(r"[.!?…]+[»\"”’)\]]*(?=\s)")


class Document:
    """Разобранная диссертация. Создаётся из главного .tex-файла."""

    def __init__(self, main_path: str):
        self.main_path = os.path.abspath(main_path)
        (self.root, lines, self.origins, self.blank_src,
         self.files, self.warnings) = _load(self.main_path)
        self.raw = "\n".join(lines)
        self.line_starts: List[int] = []
        off = 0
        for ln in lines:
            self.line_starts.append(off)
            off += len(ln) + 1

        self.headings: List[Heading] = []
        self.math_spans: List[Tuple[int, int]] = []
        self.cites: List[Tuple[int, str]] = []
        self.refs: List[Tuple[int, str]] = []
        self.labels: List[Tuple[int, str]] = []
        self.float_spans: List[Tuple[int, int, str]] = []
        self.caption_spans: List[Tuple[int, int]] = []
        self.list_spans: List[Tuple[int, int]] = []
        self.item_offsets: List[int] = []
        self.env_begins: List[Tuple[int, str]] = []
        self.forced_breaks: List[int] = []
        self.body_start = 0
        self.body_end = len(self.raw)

        self._mask()
        self._segment()

    # ---------------------------------------------------------------- места
    def loc(self, off: int) -> Tuple[str, int]:
        idx = bisect.bisect_right(self.line_starts, off) - 1
        idx = max(0, min(idx, len(self.origins) - 1))
        return self.origins[idx]

    def where(self, off: int) -> str:
        path, line = self.loc(off)
        return f"{os.path.relpath(path, self.root)}:{line}"

    def unit_of(self, off: int) -> int:
        starts = [u.start for u in self.units]
        return max(0, bisect.bisect_right(starts, off) - 1)

    # ----------------------------------------------------------- маскирование
    def _mask(self) -> None:
        raw = self.raw
        buf = _Buf(raw)

        # 1. Преамбула и всё после \end{document}
        m = re.search(r"\\begin\s*\{document\}", raw)
        if m:
            self.body_start = m.end()
            buf.blank(0, m.end())
        m = re.search(r"\\end\s*\{document\}", raw)
        if m:
            self.body_end = m.start()
            buf.blank(m.start(), len(raw))

        # 2. Verbatim-подобные окружения, \iffalse … \fi, \verb
        s = buf.text()
        names = "|".join(re.escape(n) for n in VERBATIM_ENVS)
        for m in re.finditer(r"\\begin\s*\{(" + names + r")(\*?)\}.*?\\end\s*\{\1\2\}", s, re.S):
            buf.blank(m.start(), m.end())
        s = buf.text()
        for m in re.finditer(r"\\iffalse\b.*?\\fi\b", s, re.S):
            buf.blank(m.start(), m.end())
        s = buf.text()
        for m in re.finditer(r"\\(?:verb|lstinline)\*?([^\w\s{])(.*?)\1", s):
            buf.blank(m.start(), m.end())

        # 3. Выключные формулы
        s = buf.text()
        names = "|".join(MATH_ENVS)
        pats = [r"\\begin\s*\{(" + names + r")(\*?)\}.*?\\end\s*\{\1\2\}",
                r"\\\[.*?\\\]", r"\$\$.*?\$\$"]
        for pat in pats:
            s = buf.text()
            for m in re.finditer(pat, s, re.S):
                self.math_spans.append((m.start(), m.end()))
                buf.blank(m.start(), m.end())
                buf.put(m.start(), MATH_TOKEN)

        # 4. Строчные формулы
        s = buf.text()
        for m in re.finditer(r"\\\(.*?\\\)", s, re.S):
            self.math_spans.append((m.start(), m.end()))
            buf.blank(m.start(), m.end())
            buf.put(m.start(), MATH_TOKEN)
        s = buf.text()
        for m in re.finditer(r"(?<!\\)\$(?:\\.|[^$\\])+?\$", s, re.S):
            self.math_spans.append((m.start(), m.end()))
            buf.blank(m.start(), m.end())
            buf.put(m.start(), MATH_TOKEN)
        self.math_spans.sort()

        # 5. Плавающие объекты: оставить только подписи
        s = buf.text()
        names = "|".join(FLOAT_ENVS)
        for m in re.finditer(r"\\begin\s*\{(" + names + r")(\*?)\}.*?\\end\s*\{\1\2\}", s, re.S):
            kind = "table" if "table" in m.group(1) else "figure"
            self.float_spans.append((m.start(), m.end(), kind))
            keep: List[Tuple[int, str]] = []
            for c in re.finditer(r"\\caption(?:of)?\s*(?:\[[^\]]*\])?\s*\{", s[m.start():m.end()]):
                b = m.start() + c.end() - 1
                e = match_brace(s, b)
                if e != -1 and e <= m.end():
                    keep.append((b + 1, s[b + 1:e]))
                    self.caption_spans.append((b + 1, e))
            buf.blank(m.start(), m.end())
            for pos, txt in keep:
                for k, ch in enumerate(txt):
                    buf.c[pos + k] = ch
        s = buf.text()
        names = "|".join(TABULAR_ENVS)
        for m in re.finditer(r"\\begin\s*\{(" + names + r")(\*?)\}.*?\\end\s*\{\1\2\}", s, re.S):
            buf.blank(m.start(), m.end())

        # 6. Цитирования, ссылки, метки, URL
        s = buf.text()
        for m in re.finditer(r"\\(?:no)?cite[a-zA-Z]*\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}", s):
            for key in m.group(1).split(","):
                if key.strip():
                    self.cites.append((m.start(), key.strip()))
            buf.blank(m.start(), m.end())
        s = buf.text()
        for m in re.finditer(r"\\(?:eq|auto|c|C|page|name|v|V|sub)?ref\*?\s*\{([^}]*)\}", s):
            for key in m.group(1).split(","):
                if key.strip():
                    self.refs.append((m.start(), key.strip()))
            buf.blank(m.start(), m.end())
            buf.put(m.start(), REF_TOKEN)
        s = buf.text()
        for m in re.finditer(r"\\label\s*\{([^}]*)\}", s):
            self.labels.append((m.start(), m.group(1).strip()))
            buf.blank(m.start(), m.end())
        s = buf.text()
        for m in re.finditer(r"\\url\s*\{[^}]*\}", s):
            buf.blank(m.start(), m.end())
            buf.put(m.start(), REF_TOKEN)

        # 7. Сноски — вне прозы (их текст не участвует в статистике)
        s = buf.text()
        for m in re.finditer(r"\\footnote(?:text)?\s*(?:\[[^\]]*\])?\s*\{", s):
            b = m.end() - 1
            e = match_brace(s, b)
            if e != -1:
                buf.blank(m.start(), e + 1)

        # 8. Заголовки
        s = buf.text()
        lv = "|".join(LEVELS)
        for m in re.finditer(r"\\(" + lv + r")(\*?)\s*(?:\[[^\]]*\])?\s*\{", s):
            b = m.end() - 1
            e = match_brace(s, b)
            if e == -1:
                continue
            title = _clean_inline(s[b + 1:e])
            self.headings.append(Heading(m.group(1), title, m.start(), e + 1))
            buf.blank(m.start(), e + 1)
            self.forced_breaks += [m.start(), e + 1]
        s = buf.text()
        for m in re.finditer(r"\\begin\s*\{abstract\}", s):
            self.headings.append(Heading("abstract", "Аннотация (abstract)", m.start(), m.end()))
        self.headings.sort(key=lambda h: h.start)

        # 9. Списки (с учётом вложенности)
        s = buf.text()
        names = "|".join(re.escape(n) for n in LIST_ENVS)
        stack: List[int] = []
        for m in re.finditer(r"\\(begin|end)\s*\{(" + names + r")\}", s):
            if m.group(1) == "begin":
                stack.append(m.start())
            elif stack:
                start = stack.pop()
                if not stack:
                    self.list_spans.append((start, m.end()))
        for m in re.finditer(r"\\item\b\s*(?:\[[^\]]*\])?", s):
            self.item_offsets.append(m.start())
            buf.blank(m.start(), m.end())

        # 10. Команды, аргументы которых не являются прозой
        s = buf.text()
        names = "|".join(DROP_CMDS)
        for m in re.finditer(r"\\(" + names + r")(?![a-zA-Z@])\*?", s):
            end = consume_args(s, m.end())
            buf.blank(m.start(), end)
        s = buf.text()
        names = "|".join(FIRST_ARG_DROP)
        for m in re.finditer(r"\\(" + names + r")(?![a-zA-Z@])\*?", s):
            n_args = 2 if m.group(1) == "resizebox" else 1
            j = m.end()
            j2 = skip_ws(s, j)
            if j2 < len(s) and s[j2] == "[":
                k = s.find("]", j2)
                j = k + 1 if k != -1 else j
            for _ in range(n_args):
                j2 = skip_ws(s, j)
                if j2 < len(s) and s[j2] == "{":
                    k = match_brace(s, j2)
                    if k == -1:
                        break
                    j = k + 1
            buf.blank(m.start(), j)
        s = buf.text()
        for m in re.finditer(r"\\par\b", s):
            self.forced_breaks.append(m.start())
            buf.blank(m.start(), m.end())

        # 11. Остальные \begin / \end — границы абзацев
        s = buf.text()
        for m in re.finditer(r"\\(begin|end)\s*\{([^}]*)\}", s):
            end = m.end()
            if m.group(1) == "begin":
                self.env_begins.append((m.start(), m.group(2)))
                # аргументы окружений — настройки, подписи и метки, не проза
                same_line = m.group(2).rstrip("*") not in ENV_WITH_ARG
                end = consume_args(s, end, 4, same_line=same_line)
            self.forced_breaks.append(m.start())
            buf.blank(m.start(), end)

        # 12. Спецсимволы (замены той же длины)
        s = buf.text()
        repl = [
            (r'"(?:---|--~|--\*|~|=|-|"|\||`|\')', None),     # babel-сокращения
            (r'"<', "«"), (r'">', "»"),
            (r"\\(?:ldots|dots|textellipsis)(?![a-zA-Z])", "…"),
            (r"\\No(?![a-zA-Z])", "№"),
            (r"\\(?:guillemotleft|guillemetleft|flqq)(?![a-zA-Z])", "«"),
            (r"\\(?:guillemotright|guillemetright|frqq)(?![a-zA-Z])", "»"),
            (r"\\glqq(?![a-zA-Z])", "„"), (r"\\grqq(?![a-zA-Z])", "“"),
            (r"\\textendash(?![a-zA-Z])", "–"), (r"\\textemdash(?![a-zA-Z])", "—"),
            (r"\\\\\*?(?:\[[^\]]*\])?", ""),
            (r"\\[%&_#$]", None),
            (r"\\[,;:! @/]", ""),
            (r"---", "—"), (r"--", "–"), (r"<<", "«"), (r">>", "»"),
            (r"``", "“"), (r"''", "”"), (r",,", "„"),
        ]
        for pat, rep in repl:
            s = buf.text()
            for m in re.finditer(pat, s):
                buf.blank(m.start(), m.end())
                if rep is None:
                    if pat.startswith(r"\\["):          # \% → %
                        buf.put(m.start(), m.group(0)[1])
                    elif m.group(0) == '"---':
                        buf.put(m.start(), "—")
                elif rep:
                    buf.put(m.start(), rep)

        # 13. Прочие команды и фигурные скобки
        s = buf.text()
        for m in re.finditer(r"\\[a-zA-Z@]+\*?(?:[ \t]*\[[^\]\n]*\])*|\\.", s):
            buf.blank(m.start(), m.end())
        s = buf.text()
        for i, ch in enumerate(s):
            if ch in "{}~":
                buf.c[i] = " "
        self.masked = buf.text()

    # ----------------------------------------------------------- сегментация
    def _segment(self) -> None:
        breaks = set(self.forced_breaks)
        for i, is_blank in enumerate(self.blank_src):
            if is_blank:
                breaks.add(self.line_starts[i])
        for a, b in self.list_spans + self.caption_spans:
            breaks.add(a)
            breaks.add(b)
        for a, b, _ in self.float_spans:
            breaks.add(a)
            breaks.add(b)
        breaks.add(self.body_start)
        breaks.add(self.body_end)
        cuts = sorted(x for x in breaks if self.body_start <= x <= self.body_end)

        # Разделы верхнего уровня
        levels = {h.level for h in self.headings}
        if "chapter" in levels:
            top = {"chapter", "part", "abstract"}
        elif "section" in levels:
            top = {"section", "part", "abstract"}
        else:
            top = {"abstract"}
        tops = [h for h in self.headings if h.level in top]
        self.units: List[Unit] = []
        first_start = tops[0].start if tops else self.body_end
        self.units.append(Unit(0, "CH00", "До первого раздела", "front",
                               self.body_start, first_start))
        for h in tops:
            self.units[-1].end = h.start
            idx = len(self.units)
            self.units.append(Unit(idx, f"CH{idx:02d}", h.title or h.level, h.level,
                                   h.start, self.body_end))
        unit_starts = [u.start for u in self.units]
        for h in self.headings:
            if h.level not in top:
                u = max(0, bisect.bisect_right(unit_starts, h.start) - 1)
                self.units[u].subheadings.append(h)

        caps = sorted(self.caption_spans)
        lists = sorted(self.list_spans)

        def inside(spans, a):
            i = bisect.bisect_right([x[0] for x in spans], a) - 1
            return i >= 0 and spans[i][0] <= a < spans[i][1]

        self.paragraphs: List[Paragraph] = []
        for a, b in zip(cuts, cuts[1:]):
            chunk = self.masked[a:b]
            if not LETTER_RE.search(chunk):
                continue
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            a2, b2 = a + lead, b - trail
            kind = "caption" if inside(caps, a2) else "list" if inside(lists, a2) else "prose"
            u = max(0, bisect.bisect_right(unit_starts, a2) - 1)
            p = Paragraph(a2, b2, kind, u)
            p.sentences = self._split_sentences(a2, b2)
            if p.sentences:
                self.paragraphs.append(p)
                self.units[u].paragraphs.append(p)
        # убрать пустой «До первого раздела»
        if not self.units[0].paragraphs and len(self.units) > 1:
            self.units.pop(0)
            for i, u in enumerate(self.units):
                u.index = i
            for p in self.paragraphs:
                p.unit -= 1

    def _split_sentences(self, a: int, b: int) -> List[Sentence]:
        text = self.masked[a:b]
        out: List[Sentence] = []
        start = 0
        for m in SENT_END_RE.finditer(text):
            end = m.end()
            j = end
            while j < len(text) and text[j].isspace():
                j += 1
            if j >= len(text):
                continue
            nxt = text[j]
            if not (nxt.isupper() or nxt in "«„“\"(" or nxt.isdigit()):
                continue
            if m.group(0)[0] == ".":
                prev = re.search(r"([^\W\d_]+)\s*$", text[start:m.start()])
                if prev:
                    tok = prev.group(1)
                    if tok.lower() in ABBREV_NOBREAK or (len(tok) == 1 and tok.isupper()):
                        continue
            self._add_sentence(out, a + start, a + end)
            start = j
        self._add_sentence(out, a + start, b)
        return out

    def _add_sentence(self, out: List[Sentence], a: int, b: int) -> None:
        txt = " ".join(self.masked[a:b].split())
        words = WORD_RE.findall(txt)
        if words and LETTER_RE.search(txt):
            out.append(Sentence(a, b, txt, words))

    # ------------------------------------------------------------ выборки
    def prose_sentences(self, unit: Optional[int] = None) -> List[Sentence]:
        res: List[Sentence] = []
        for p in self.paragraphs:
            if p.kind == "prose" and (unit is None or p.unit == unit):
                res.extend(p.sentences)
        return res

    def find_units(self, query: Optional[str]) -> List[Unit]:
        """Номер (1, CH03) или часть названия раздела. None — все разделы."""
        if not query:
            return list(self.units)
        q = query.strip()
        m = re.fullmatch(r"(?:CH)?0*(\d+)", q, re.I)
        if m:
            return [u for u in self.units if u.uid == f"CH{int(m.group(1)):02d}"]
        return [u for u in self.units if q.lower() in u.title.lower()]

    def snippet(self, a: int, b: int, width: int = 150) -> str:
        txt = " ".join(self.masked[a:b].split())
        txt = re.sub(r"\s+([,.;:!?)])", r"\1", txt)
        return txt if len(txt) <= width else txt[: width - 1] + "…"


def _clean_inline(s: str) -> str:
    s = re.sub(r"\\\\", " ", s)
    s = re.sub(r"\$[^$]*\$", "ⓜ", s)
    s = re.sub(r"\\[a-zA-Z@]+\*?", " ", s)
    s = re.sub(r"[{}~]", " ", s)
    return " ".join(s.split())


def lemmas_of(words: List[str]) -> List[str]:
    return [lemma(w) for w in words if LETTER_RE.search(w) and w not in (MATH_TOKEN, REF_TOKEN)]


def mattr(tokens: List[str], window: int = 300) -> Optional[float]:
    """Moving-Average Type-Token Ratio. Не зависит от длины текста, в отличие от TTR."""
    n = len(tokens)
    if n == 0:
        return None
    if n <= window:
        return len(set(tokens)) / n
    cnt = Counter(tokens[:window])
    total = len(cnt)
    for i in range(window, n):
        out = tokens[i - window]
        cnt[out] -= 1
        if cnt[out] == 0:
            del cnt[out]
        cnt[tokens[i]] += 1
        total += len(cnt)
    return total / (n - window + 1) / window
