#!/usr/bin/env python3
"""Снимок исходной диссертации до правок — эталон для guard.py.

  python3 snapshot.py /path/to/thesis            # → /path/to/thesis/thesis_optimization/original/
  python3 snapshot.py /path/to/thesis --dest DIR

Копирует исходники (.tex, .bib, .sty, .cls, изображения и т. п.) без артефактов сборки.
Существующий снимок не перезаписывается: после начала правок он единственный
эталон. Пересоздать его можно только флагом --force.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

SKIP_DIRS = {".git", ".svn", "thesis_optimization", "__pycache__", "_minted", "build", "out"}
SKIP_EXT = {".aux", ".log", ".out", ".toc", ".lof", ".lot", ".bbl", ".blg", ".bcf", ".fls",
            ".fdb_latexmk", ".synctex", ".gz", ".xdv", ".dvi", ".run.xml", ".idx", ".ind",
            ".ilg", ".nav", ".snm", ".vrb", ".pdf"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("thesis_dir", help="каталог с исходниками диссертации")
    ap.add_argument("--dest", help="куда положить снимок")
    ap.add_argument("--force", action="store_true", help="перезаписать существующий снимок")
    args = ap.parse_args(argv)

    src = os.path.abspath(args.thesis_dir)
    if not os.path.isdir(src):
        print(f"Каталог не найден: {src}", file=sys.stderr)
        return 2
    dest = os.path.abspath(args.dest or os.path.join(src, "thesis_optimization", "original"))
    if os.path.exists(dest) and os.listdir(dest):
        if not args.force:
            print(f"Снимок уже существует: {dest}\n"
                  f"Он нужен как эталон для guard.py. Чтобы пересоздать, добавьте --force "
                  f"(только если правки ещё не начаты).", file=sys.stderr)
            return 1
        shutil.rmtree(dest)

    copied = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not os.path.join(root, d).startswith(dest)]
        for name in files:
            if os.path.splitext(name)[1].lower() in SKIP_EXT or name.endswith(".synctex.gz"):
                continue
            rel = os.path.relpath(os.path.join(root, name), src)
            target = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(os.path.join(root, name), target)
            copied += 1
    print(f"Снимок создан: {dest} (файлов: {copied})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
