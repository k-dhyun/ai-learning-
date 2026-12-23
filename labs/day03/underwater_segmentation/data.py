import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'data'
DATA = next((BASE / n for n in ('suim', 'SUIM') if (BASE / n).is_dir()), BASE / 'suim')
OUT = ROOT / 'outputs'
NAMES = 'BW HD PF WR RO RI FV SR'.split()
PALETTE = ((np.arange(8)[:, None] >> [2, 1, 0]) % 2 * 255).astype('uint8')
MANIFEST = OUT / 'manifests' / 'split.json'


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def rgb(path):
    with Image.open(DATA / path) as im:
        return im.convert('RGB')


def decode(path, issues=None):
    a = np.asarray(rgb(path))
    r, g, b = a.transpose(2, 0, 1)
    bad = ((r != 0) & (r != 255)) | ((g != 0) & (g != 255)) | ((b != 0) & (b != 255))
    if issues is not None and bad.any():
        issues.append(dict(file=path, pixels=int(bad.sum()), action='nearest RGB'))
    labels = (r >> 7) * 4 + (g >> 7) * 2 + (b >> 7)
    return labels


def index(folder, errors):
    files = defaultdict(list)
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.bmp', '.png', '.tif', '.tiff'):
            files[p.stem].append(p.relative_to(DATA).as_posix())
    for paths in files.values():
        if len(paths) > 1:
            errors.append(dict(duplicate=paths))
    return files


def scan(group):
    errors, rows, issues = [], [], []
    images, masks = [index(DATA / group / d, errors) for d in ('images', 'masks')]
    for key in sorted(images.keys() | masks.keys()):
        if not images[key] or not masks[key]:
            errors.append(dict(unpaired=images[key] + masks[key]))
            continue
        if len(images[key]) != 1 or len(masks[key]) != 1:
            continue
        image, mask = images[key][0], masks[key][0]
        try:
            w, h = rgb(image).size
            y = decode(mask, issues)
        except OSError as e:
            errors.append(dict(id=key, error=str(e)))
            continue
        mh, mw = y.shape
        if y.shape == (h+55, w) and group == 'train_val':
            issues.append(dict(id=key, image=[w,h], mask=[mw,mh], action='crop bottom 55'))
            y = y[:h]
        elif y.shape != (h,w):
            errors.append(dict(id=key, image=[w,h], mask=[mw,mh]))
            continue
        counts = np.bincount(y.ravel(), minlength=8)[:8].tolist()
        rows.append(dict(id=key, image=image, mask=mask, width=w, height=h,
                         mask_width=mw, mask_height=mh, **dict(zip(NAMES, counts))))
    print(group, 'size mismatches:', sum('id' in v for v in issues),
          'non-palette masks:', sum('pixels' in v for v in issues),
          'pixels:', sum(v.get('pixels', 0) for v in issues), flush=True)
    return rows, errors, issues


def stats(rows):
    return {c: dict(pixels=sum(r[c] for r in rows), images=sum(r[c] > 0 for r in rows)) for c in NAMES}


def audit():
    report = dict(palette=dict(zip(NAMES, PALETTE.tolist())))
    for group, expected in [('train_val', 1525), ('TEST', 110)]:
        rows, errors, issues = scan(group)
        sizes = Counter(f"{r['width']}x{r['height']}" for r in rows)
        report[group] = dict(pairs=len(rows), expected=expected, sizes=sizes, classes=stats(rows), errors=errors, issues=issues)
        if rows:
            table(OUT / 'audit' / f'{group}.csv', rows)
        print(group, len(rows), '/', expected, 'issues:', len(errors), errors[:1], flush=True)
    dump(OUT / 'audit' / 'audit.json', report)


def stratify(rows, seed):
    rng = np.random.default_rng(seed)
    presence = np.array([[r[c] > 0 for c in NAMES] for r in rows])
    n = len(rows)
    k = round(n * .15)
    capacity = np.array([n - 2*k, k, k])
    need = np.outer(capacity / n, presence.sum(0))
    pending = np.ones(n, bool)
    groups = dict(train=[], val=[], internal=[])
    while pending.any():
        counts = presence[pending].sum(0)
        rare = np.where(counts, counts, n + 1).argmin()
        for i in rng.permutation(np.flatnonzero(pending & presence[:, rare])):
            candidates = np.flatnonzero(capacity > 0)
            j = max(rng.permutation(candidates), key=lambda t: (need[t, rare], capacity[t]))
            groups[list(groups)[j]].append(rows[i])
            capacity[j] -= 1
            need[j] -= presence[i]
            pending[i] = False
    return groups


def split(seed, force):
    if (MANIFEST.exists() or MANIFEST.with_name('data_manifest.csv').exists()) and not force:
        raise SystemExit('split.json exists. Reuse it or specify --force.')
    rows, errors, issues = scan('train_val')
    if errors or len(rows) < 4:
        raise SystemExit(f'Run audit first: {errors[:2]}')
    groups = stratify(rows, seed)
    dump(MANIFEST, dict(seed=seed, groups=groups, issues=issues, stats={s: stats(v) for s, v in groups.items()}))
    table(MANIFEST.with_name('data_manifest.csv'), [dict(split=s, **r) for s,v in groups.items() for r in v])
    print({s: len(v) for s,v in groups.items()})
