"""Build a portable offline dashboard from completed evaluation directories."""
import base64
import csv
import json
from pathlib import Path


def build(outputs):
    cases = []
    pictures = {}

    for path in sorted((outputs / 'evaluations').glob('*/*/*/*/summary.json')):
        root = path.parent
        record = json.loads(path.read_text(encoding='utf8'))
        with (root / 'confusion.csv').open(encoding='utf8') as f:
            record['cm'] = [list(map(int, row[1:])) for row in list(csv.reader(f))[1:]]
        with (root / 'samples.csv').open(encoding='utf8') as f:
            scores = {row['id']: float(row['miou']) for row in csv.DictReader(f)}
        gallery = []
        for file in sorted(root.glob('*.png')):
            key = file.stem.split('_', 2)[-1] if file.stem.startswith('worst_') else file.stem[8:]
            if key not in scores:
                continue
            gallery.append(dict(key=key, score=scores[key], error=file.stem.split('_')[1]
                                if file.stem.startswith('worst_') else ''))
            if key not in pictures:
                pictures[key] = base64.b64encode(file.read_bytes()).decode('ascii')
        record['gallery'] = gallery
        record['pictures'] = pictures
        pictures = {}
        cases.append(record)
    if not cases:
        raise SystemExit('No completed evaluations')
    html = Path(__file__).with_name('dashboard.template.html').read_text(encoding='utf8')
    payload = json.dumps(cases, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    dest = outputs / 'reports' / 'dashboard.html'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html.replace('/*DATA*/', payload), encoding='utf8')
    print(dest)


if __name__ == '__main__':
    build(Path(__file__).resolve().parent / 'outputs')
