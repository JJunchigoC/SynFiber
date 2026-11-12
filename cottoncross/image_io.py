"""Photographic ROI and background-tile loading shared by the paper pipelines."""
from pathlib import Path
import cv2
import numpy as np
from .common import load_json, read_image

ROOT = Path(__file__).resolve().parents[1]


def grayscale(colour):
    """Use the lossless PNG conversion of the archived real-image benchmark."""
    ok, encoded = cv2.imencode('.png', colour)
    if not ok:
        raise ValueError('Cannot encode ROI')
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def automatic_roi(image):
    """Original carrier-board edge crop; small images are treated as existing crops."""
    h, w = image.shape[:2]
    if min(h, w) < 96:
        return [0, 0, w, h]
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row = np.median(g[:, w//8:7*w//8], axis=1)
    row = cv2.GaussianBlur(row[:, None], (1, 0), 9).ravel()
    mid = float(np.median(row[h//3:2*h//3]))
    dark = np.where(row[:int(h*.28)] < mid*.72)[0]
    top = int(dark[-1]+24) if len(dark) else 16
    candidates = np.where(row[int(h*.75):] < mid*.57)[0]
    bottom = int(h*.75)+int(candidates[0])-16 if len(candidates) else h-16
    lower = g[int(h*.75):, 16:w-16]
    has_dark = (lower < mid*.45).any(axis=0)
    if has_dark.mean() > .1:
        first = np.argmax(lower[:, has_dark] < mid*.45, axis=0)+int(h*.75)
        bottom = min(bottom, int(np.quantile(first, .1))-24)
    box = [16, max(16, top), w-16, min(h-16, bottom)]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('Automatic ROI is empty; use --roi none for a cropped image')
    return box


def load_input(path, roi='auto', real_root=None):
    path = Path(path).resolve()
    colour = read_image(path)
    h, w = colour.shape[:2]
    root = Path(real_root) if real_root is not None else ROOT/'data/real'
    known = None
    if (root/'manifest.json').is_file():
        known = next((r for r in load_json(root/'manifest.json')
                      if (root/r['raw']).resolve() == path), None)
    if roi not in ('auto', 'manifest', 'none'):
        raise ValueError('roi must be auto, manifest or none')
    if roi == 'manifest' and known is None:
        raise ValueError('This file is not registered in data/real/manifest.json')
    box = ([0,0,w,h] if roi == 'none' else
           known['roi_xyxy'] if known else automatic_roi(colour))
    x0,y0,x1,y1 = map(int, box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('ROI outside image')
    return grayscale(colour[y0:y1,x0:x1]), dict(
        id=known['id'] if known else path.stem,
        group=known.get('group') if known else None,
        registered=known is not None, roi_xyxy=[x0,y0,x1,y1])


def load_tile(tile, root):
    root = Path(root)
    if 'path' in tile:
        return read_image(root/tile['path'], True)
    records = load_json(root/'manifest.json')
    row = next(r for r in records if r['id'] == tile['source_id'])
    image = read_image(root/row['raw'])
    x0,y0,x1,y1 = tile['xyxy_original']
    return grayscale(image[y0:y1,x0:x1])
