#!/usr/bin/env python3
"""Тесты скриптов навыка. Запуск из корня навыка:

    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import analyze  # noqa: E402
import guard  # noqa: E402
import snapshot  # noqa: E402
from texparse import Document, MATH_TOKEN  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "thesis")
MAIN = os.path.join(FIXTURE, "main.tex")


def line_of(relpath: str, needle: str) -> str:
    with open(os.path.join(FIXTURE, relpath), encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if needle in line:
                return f"{relpath}:{i}"
    raise AssertionError(f"{needle!r} нет в {relpath}")


def edit(path: str, old: str, new: str) -> None:
    with open(path, encoding="utf-8") as fh:
        s = fh.read()
    assert old in s, (path, old)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(s.replace(old, new, 1))


class ParseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = Document(MAIN)

    def test_includes_resolved(self):
        rel = [os.path.relpath(f, FIXTURE) for f in self.doc.files]
        self.assertEqual(rel, ["main.tex", os.path.join("chapters", "ch1_review.tex"),
                               os.path.join("chapters", "ch2_method.tex")])
        self.assertEqual(self.doc.warnings, [])

    def test_units(self):
        titles = [u.title for u in self.doc.units]
        self.assertEqual(titles, ["Аннотация (abstract)", "Введение", "Обзор литературы",
                                  "Предлагаемый метод", "Заключение"])
        self.assertEqual([u.uid for u in self.doc.units], ["CH01", "CH02", "CH03", "CH04", "CH05"])

    def test_comment_line_does_not_split_paragraph(self):
        abstract = self.doc.units[0]
        self.assertEqual(len(abstract.paragraphs), 1)
        self.assertEqual(len(abstract.paragraphs[0].sentences), 4)

    def test_masking_removes_latex(self):
        for p in self.doc.paragraphs:
            seg = self.doc.masked[p.start:p.end]
            self.assertNotIn("\\", seg, seg)
            self.assertNotIn("{", seg, seg)
        self.assertNotIn("0.412", self.doc.masked, "числа таблицы не должны попадать в прозу")
        self.assertNotIn("комментарий", self.doc.masked)

    def test_masking_keeps_length(self):
        self.assertEqual(len(self.doc.masked), len(self.doc.raw))

    def test_formulas_and_kinds(self):
        method = self.doc.units[3]
        self.assertIn(MATH_TOKEN, self.doc.masked[method.start:method.end])
        kinds = {p.kind for p in self.doc.paragraphs}
        self.assertEqual(kinds, {"prose", "list", "caption"})
        captions = [self.doc.snippet(p.start, p.end) for p in self.doc.paragraphs if p.kind == "caption"]
        self.assertTrue(any("Архитектура модели" in c for c in captions))

    def test_initials_and_abbreviations_do_not_split(self):
        review = self.doc.units[2]
        sents = [s.text for p in review.paragraphs for s in p.sentences]
        self.assertTrue(any("Хинтоном в 2006 г. и развит позже" in s for s in sents), sents)

    def test_line_mapping(self):
        off = self.doc.masked.index("Многие исследователи")
        self.assertEqual(self.doc.where(off), line_of("main.tex", "Многие исследователи"))
        off = self.doc.masked.index("Надеемся")
        self.assertEqual(self.doc.where(off), line_of("chapters/ch2_method.tex", "Надеемся"))


class AnalyzeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lex = analyze.load_lexicon()
        cls.res = analyze.analyze(MAIN, cls.lex)
        cls.codes = {e["id"]: e for e in cls.res["codes"]}

    def test_expected_patterns_found(self):
        expected = {"T02", "C01", "C04", "L01", "ST01", "C02", "C03", "L07", "S01", "L05",
                    "S04", "L06", "T04", "S05", "F03", "S03", "C07"}
        self.assertTrue(expected <= set(self.codes), expected - set(self.codes))

    def test_c02_requires_missing_cite(self):
        self.assertEqual(self.codes["C02"]["count"], 1)
        self.assertIn("Многие исследователи", self.codes["C02"]["where"][0])

    def test_st01_skips_sentences_with_numbers(self):
        self.assertEqual(self.codes["ST01"]["count"], 1)
        self.assertIn(line_of("main.tex", "значительно повышает"), self.codes["ST01"]["where"][0])

    def test_t02_only_at_sentence_start(self):
        self.assertEqual(self.codes["T02"]["count"], 1)

    def test_flat_runs(self):
        by_uid = {u["uid"]: u for u in self.res["all_units"]}
        self.assertGreaterEqual(by_uid["CH03"]["flat_runs"], 1)
        self.assertEqual(by_uid["CH04"]["flat_runs"], 0)

    def test_hot_paragraph_order(self):
        first = self.res["hot_paragraphs"][0]
        self.assertEqual(first["uid"], "CH01")

    def test_unit_filter(self):
        res = analyze.analyze(MAIN, self.lex, "Предлагаемый")
        self.assertEqual([u["uid"] for u in res["units"]], ["CH04"])
        self.assertTrue(all(h["where"].startswith("chapters/ch2_method.tex") for h in res["hits"]))

    def test_markdown_and_json_render(self):
        md = analyze.to_markdown(self.res, True, self.res)
        self.assertIn("## Тепловая карта паттернов", md)
        self.assertIn("## Сравнение с исходником", md)
        json.dumps(self.res, ensure_ascii=False)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.orig = os.path.join(self.tmp, "orig")
        self.edit = os.path.join(self.tmp, "edit")
        shutil.copytree(FIXTURE, self.orig)
        shutil.copytree(FIXTURE, self.edit)
        with open(os.path.join(ROOT, "scripts", "lexicon_ru.json"), encoding="utf-8") as fh:
            self.lex = json.load(fh)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_guard(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out):
            code = guard.main([os.path.join(self.orig, "main.tex"),
                               os.path.join(self.edit, "main.tex"), *extra])
        return code, out.getvalue()

    def test_identical_is_clean(self):
        code, out = self.run_guard()
        self.assertEqual(code, 0, out)
        self.assertIn("замечаний нет", out)

    def test_careful_edit_passes(self):
        edit(os.path.join(self.edit, "main.tex"),
             "Кроме того, модель значительно повышает точность прогноза.",
             "Модель также значительно повышает точность прогноза.")
        edit(os.path.join(self.edit, "main.tex"),
             "Следует отметить, что эта проблема остаётся нерешённой.",
             "Эта проблема остаётся нерешённой.")
        code, out = self.run_guard()
        self.assertEqual(code, 0, out)
        self.assertNotIn("переписан сильно", out)

    def test_damage_is_detected(self):
        e = self.edit
        edit(os.path.join(e, "chapters", "ch1_review.tex"),
             "Autoformer~\\cite{wu2021autoformer} встраивает", "Autoformer встраивает")
        edit(os.path.join(e, "chapters", "ch2_method.tex"), "X_s = X - X_t", "X_s = X + X_t")
        edit(os.path.join(e, "main.tex"), "снижение MSE на 5,0\\,\\%", "снижение MSE на 7,3\\,\\%")
        edit(os.path.join(e, "chapters", "ch2_method.tex"),
             "Возможно, в определённой степени такая декомпозиция потенциально может улучшать",
             "Такая декомпозиция улучшает")
        edit(os.path.join(e, "chapters", "ch2_method.tex"), "Модуль SAM вероятно снижает",
             "Модуль SAM снижает")
        edit(os.path.join(e, "main.tex"), "Многие исследователи отмечают, что Transformer плохо работает",
             "Впервые показано, что модель плохо работает")
        edit(os.path.join(e, "chapters", "ch1_review.tex"), "\\item разреженное внимание;",
             "\\item \\textbf{разреженное внимание;")
        edit(os.path.join(e, "chapters", "ch2_method.tex"), "Результаты приведены в таблице",
             "MSE модели составила 0,412. **Важно**: результаты приведены в таблице")
        code, out = self.run_guard()
        self.assertEqual(code, 1)
        for needle in ["Пропал \\cite{wu2021autoformer}", "Изменена формула", "Пропало число «5,0»",
                       "Новое число «7,3»", "не закрыто фигурных скобок", "остаток Markdown «**Важно**»",
                       "Оговорок стало меньше", "«впервые» +1", "Пропали латинские термины: Transformer",
                       "Число «0,412» добавлено"]:
            self.assertIn(needle, out)
        self.assertNotIn("остаток Markdown «**Ключевой", out.split("## Сведения")[0],
                         "старый Markdown из исходника не должен считаться ошибкой правки")

    def test_rewrite_is_flagged_and_can_be_allowed(self):
        edit(os.path.join(self.edit, "chapters", "ch1_review.tex"),
             "Informer~\\cite{zhou2021informer} снижает сложность самовнимания до $O(L \\log L)$ "
             "за счёт разреженного отбора запросов. Autoformer~\\cite{wu2021autoformer} встраивает "
             "декомпозицию ряда в каждый слой.",
             "За счёт разреженного отбора запросов Informer~\\cite{zhou2021informer} уменьшает "
             "стоимость самовнимания до $O(L \\log L)$, тогда как Autoformer~\\cite{wu2021autoformer} "
             "добавляет разложение ряда в каждый слой сети.")
        code, out = self.run_guard("--rewrite-threshold", "0.9")
        self.assertIn("переписан сильно", out)
        code, out = self.run_guard("--rewrite-threshold", "0.9", "--allow-rewrite")
        self.assertNotIn("переписан сильно", out)
        self.assertEqual(code, 0, out)

    def test_unit_scope(self):
        edit(os.path.join(self.edit, "main.tex"), "снижение MSE на 5,0\\,\\%", "снижение MSE на 7,3\\,\\%")
        code, out = self.run_guard("--unit", "Обзор")
        self.assertEqual(code, 0, out)


class SnapshotTest(unittest.TestCase):
    def test_snapshot_refuses_overwrite(self):
        tmp = tempfile.mkdtemp()
        try:
            src = os.path.join(tmp, "thesis")
            shutil.copytree(FIXTURE, src)
            open(os.path.join(src, "main.aux"), "w").close()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(snapshot.main([src]), 0)
            dest = os.path.join(src, "thesis_optimization", "original")
            self.assertTrue(os.path.isfile(os.path.join(dest, "chapters", "ch2_method.tex")))
            self.assertFalse(os.path.exists(os.path.join(dest, "main.aux")))
            with redirect_stderr(io.StringIO()):
                self.assertEqual(snapshot.main([src]), 1)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(snapshot.main([src, "--force"]), 0)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
