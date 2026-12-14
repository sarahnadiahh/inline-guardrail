"""Inventory new lecture PDFs without generating claims or using a model."""
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'training_data/new_lecture_sources_v1'
SOURCES = [
    ('chopin', Path('C:/Users/User/Downloads/Telegram Desktop/[COM] Week 5_2 Chopin.pdf'), 'train'),
    ('beethoven', Path('C:/Users/User/Downloads/Telegram Desktop/[COM] WEEK 5-1 Beethoven-1 Classical.pdf'), 'validation'),
    ('russian', Path('C:/Users/User/Downloads/Telegram Desktop/[COM] Week 11_2 0515 Russian.pdf'), 'train'),
    ('shinhallyu', Path('C:/Users/User/Downloads/Week12-_-Shinhallyu.pdf'), 'train'),
    ('democratization', Path('C:/Users/User/Downloads/19_Democratization Movement.pdf'), 'reserved_test'),
]


def main():
    if OUT.exists():
        raise SystemExit('Output exists; preserve the previous inventory.')
    # Fail before writing partial output if a source is missing.
    for _, path, _ in SOURCES:
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True)
    inventory = []
    for key, path, partition in SOURCES:
        reader = PdfReader(path)
        # Reserve the test document before reading its content or drafting claims.
        pages = [] if partition == 'reserved_test' else [
            {'page': i + 1, 'text': page.extract_text() or ''}
            for i, page in enumerate(reader.pages)
        ]
        row = dict(id=key, filename=path.name, path=str(path),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   bytes=path.stat().st_size, pages=len(reader.pages),
                   proposed_partition=partition,
                   text_extracted=partition != 'reserved_test')
        if pages:
            row.update(pages_with_text=sum(bool(p['text'].strip()) for p in pages),
                       sparse_pages=[p['page'] for p in pages if len(p['text'].split()) < 20])
            (OUT / f'{key}_pages.json').write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding='utf-8')
            (OUT / f'{key}_extracted.txt').write_text('\n\n'.join(
                f"=== PDF PAGE {p['page']} ===\n{p['text']}" for p in pages), encoding='utf-8')
        inventory.append(row)
    (OUT / 'sources.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'README.md').write_text(
        '# New lecture sources: proposed document split\n\n'
        'Training: Chopin, Russian music, Shinhallyu.\n'
        'Development validation: Beethoven.\n'
        'Reserved test: Democratization Movement. Test text has not been extracted.\n\n'
        'The split separates documents, but does not establish absence of historical or semantic overlap. '
        'Training and validation texts require extraction review before claims are drafted. '
        'Sparse pages may contain diagrams or images not represented in extracted text. '
        'Physical PDF page numbers are retained. No OCR, model scoring, training, or deployment changes were performed.\n', encoding='utf-8')
    print(json.dumps(inventory, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
