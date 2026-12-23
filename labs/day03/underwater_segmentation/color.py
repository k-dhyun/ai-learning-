from functools import lru_cache

import numpy as np
from PIL import Image, ImageCms, ImageDraw

from data import OUT, PALETTE, decode, dump, rgb

# Reuse LittleCMS transforms across samples in each worker.
@lru_cache
def transform(forward):
    s, lab = ImageCms.createProfile('sRGB'), ImageCms.createProfile('LAB')
    args = (s, lab, 'RGB', 'LAB') if forward else (lab, s, 'LAB', 'RGB')
    return ImageCms.buildTransform(*args)


def equalize(lightness, tiles, clip):
    h, w = lightness.shape
    a = np.pad(lightness, ((0, -h % tiles), (0, -w % tiles)), mode='reflect')
    th, tw = np.array(a.shape) // tiles
    blocks = a.reshape(tiles, th, tiles, tw).transpose(0, 2, 1, 3).reshape(-1, th*tw)
    hist = np.stack([np.bincount(row, minlength=256) for row in blocks])
    hist = hist.clip(max=max(1, int(clip * th*tw / 256)))
    # Redistribute excess uniformly with fractional counts, interpolate tile centers.
    redistributed = hist + (th*tw - hist.sum(1, keepdims=True)) / 256
    lut = (redistributed.cumsum(1) * (255 / (th*tw))).reshape(tiles, tiles, 256)

    def axis(n, step):
        pos = ((np.arange(n) + .5) / step - .5).clip(0, tiles-1)
        lo = pos.astype(int)
        return lo, np.minimum(lo+1, tiles-1), pos-lo

    x, xx, dx = axis(w, tw)
    y, yy, dy = axis(h, th)

    def horizontal(row):
        return (1-dx)*lut[row[:, None], x, lightness] + dx*lut[row[:, None], xx, lightness]

    return np.rint((1-dy[:, None])*horizontal(y) + dy[:, None]*horizontal(yy)).astype('uint8')


def correct(im, condition, cfg):
    if condition in ('B', 'D'):
        a = np.asarray(im, dtype=np.float32)
        means = a.mean((0, 1))
        gain = (means.mean() / means.clip(min=1e-6)).clip(*cfg['gain'])
        im = Image.fromarray(np.rint(a * gain).clip(0, 255).astype('uint8'))
    if condition in ('C', 'D'):
        l, a, b = ImageCms.applyTransform(im, transform(True)).split()
        l = Image.fromarray(equalize(np.asarray(l), cfg['tiles'], cfg['clip']))
        im = ImageCms.applyTransform(Image.merge('LAB', (l,a,b)), transform(False))
    return im


def sample(row, cfg):
    size = tuple(cfg['size'])
    im = rgb(row['image']).resize(size, Image.Resampling.BILINEAR)
    mask = Image.fromarray(decode(row['mask'])[:row['height']]).resize(size, Image.Resampling.NEAREST)
    return im, np.array(mask)


def panel(items):
    w, h = items[0][1].size
    canvas = Image.new('RGB', (len(items)*w, h+28), '#142739')
    draw = ImageDraw.Draw(canvas)
    for i, (name, im) in enumerate(items):
        draw.text((i*w+8, 6), name, fill='white')
        canvas.paste(im, (i*w, 28))
    return canvas


def preview(rows, cfg):
    folder = OUT / 'previews'
    dump(folder / 'config.json', cfg)
    for row in rows:
        im, y = sample(row, cfg)
        mask = Image.fromarray(PALETTE[y])
        items = [(c, correct(im,c,cfg)) for c in 'ABCD']
        panel(items + [('GT', mask), ('Overlay', Image.blend(im, mask, .45))]).save(folder / (row['id']+'.png'))
    print(folder)
