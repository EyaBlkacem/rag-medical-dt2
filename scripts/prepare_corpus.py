"""
Utilitaire de préparation du corpus.

Usage :
    python scripts/prepare_corpus.py info data/raw
    python scripts/prepare_corpus.py subset <source.pdf> <sortie.pdf> <page_debut> <page_fin>
"""
import sys
from pathlib import Path

import fitz  # PyMuPDF


def pdf_info(path: Path) -> int:
    doc = fitz.open(path)
    n = len(doc)
    print(f"\n=== {path.name} : {n} pages ===")
    toc = doc.get_toc()
    if not toc:
        print("(pas de table des matières intégrée au PDF)")
    for level, title, page in toc:
        print("  " * (level - 1) + f"- {title} (p.{page})")
    doc.close()
    return n


def extract_subset(src: Path, dst: Path, start: int, end: int) -> None:
    doc = fitz.open(src)
    if not (1 <= start <= end <= len(doc)):
        raise ValueError(f"Plage invalide : le PDF contient {len(doc)} pages.")
    out = fitz.open()
    out.insert_pdf(doc, from_page=start - 1, to_page=end - 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    print(f"{dst.name} créé : pages {start} à {end} de {src.name} ({end - start + 1} pages)")
    out.close()
    doc.close()


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    command = sys.argv[1]
    if command == "info":
        target = Path(sys.argv[2])
        files = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
        total = sum(pdf_info(f) for f in files)
        print(f"\nTotal : {total} pages sur {len(files)} fichier(s)")
    elif command == "subset" and len(sys.argv) == 6:
        extract_subset(Path(sys.argv[2]), Path(sys.argv[3]),
                       int(sys.argv[4]), int(sys.argv[5]))
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()