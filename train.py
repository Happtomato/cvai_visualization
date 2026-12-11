"""Train the browser denoiser on synthetic line drawings. Requires NumPy and Pillow."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

rng = np.random.default_rng(1932)
size = 32
side = 96


def drawing():
    image = Image.new('L', (side, side))
    draw = ImageDraw.Draw(image)
    for _ in range(rng.integers(1, 6)):
        cx, cy = rng.uniform(9, 87, 2)
        rx, ry = rng.uniform(6, 49, 2)
        start = rng.uniform(0, 360)
        width = int(rng.integers(2, 10))
        box = (cx-rx, cy-ry, cx+rx, cy+ry)
        kind = rng.integers(4)
        if kind == 0:
            draw.ellipse(box, outline=255, width=width)
        elif kind == 1:
            draw.arc(box, start, start+rng.uniform(75, 280), fill=255, width=width)
        elif kind == 2:
            points = list(map(tuple, rng.uniform(4, 92, (rng.integers(2, 6), 2))))
            draw.line(points, fill=255, width=width, joint='curve')
        else:
            draw.rectangle(box, outline=255, width=width)
    return np.asarray(image.resize((size, size), Image.Resampling.BOX), dtype=np.float32) / 255


images = np.stack([drawing() for _ in range(1600)])
pad = np.pad(images, ((0, 0), (1, 1), (1, 1)))
maps = np.stack((images, np.abs(pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]),
                 np.abs(pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]),
                 np.abs(images - (pad[:, 1:-1, 2:] + pad[:, 1:-1, :-2] +
                                  pad[:, 2:, 1:-1] + pad[:, :-2, 1:-1]) * .25)), axis=-1)
pool = maps.reshape(-1, 16, 2, 16, 2, 4).max(axis=(2, 4))
latent = pool.reshape(-1, 8, 2, 8, 2, 4).mean(axis=(2, 4))
targets = images.copy()
for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
    targets = np.maximum(targets, .58 * pad[:, 1+dy:33+dy, 1+dx:33+dx])
targets = targets * 2 - 1

rows, cols = np.indices((size, size))
coords = rows.ravel(), cols.ravel()


def interpolate(dy, dx):
    row = np.clip((coords[0] + dy - 1.5) / 4, 0, 7)
    col = np.clip((coords[1] + dx - 1.5) / 4, 0, 7)
    y, x = row.astype(int), col.astype(int)
    yy, xx = np.minimum(y+1, 7), np.minimum(x+1, 7)
    u = (row-y).astype(np.float32)[None, :, None]
    v = (col-x).astype(np.float32)[None, :, None]
    return (latent[:, y, x] * (1-v) + latent[:, y, xx] * v) * (1-u) + (
        latent[:, yy, x] * (1-v) + latent[:, yy, xx] * v) * u


conditions = np.concatenate([interpolate(y, x) for y in (-3, 0, 3) for x in (-3, 0, 3)], axis=-1)
targets_pad = np.pad(targets, ((0, 0), (1, 1), (1, 1)), mode='edge')
weights = []
for fan_in, fan_out in ((46, 56), (56, 32), (32, 1)):
    weights.extend([rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out)).astype(np.float32),
                    np.zeros(fan_out, np.float32)])
first = [np.zeros_like(w) for w in weights]
second = [np.zeros_like(w) for w in weights]

for step in range(1, 1151):
    d = rng.integers(0, len(images)-80, 3072)
    y = rng.integers(0, size, len(d))
    x = rng.integers(0, size, len(d))
    t = rng.uniform(0.02, 1, (len(d), 1)).astype(np.float32)
    clean = np.stack([targets_pad[d, y+dy, x+dx] for dy in range(3) for dx in range(3)], axis=-1)
    noisy = clean * np.cos(t*np.pi/2) + rng.standard_normal(clean.shape, dtype=np.float32) * np.sin(t*np.pi/2)
    features = np.concatenate([noisy, conditions[d, y*size+x], t], axis=1)
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.maximum(features @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    error = (h2 @ w3 + b3) - clean[:, 4:5]
    delta = error * (1 + .6 * (clean[:, 4:5] > -.6)) / len(d)
    d2 = (delta @ w3.T) * (h2 > 0)
    d1 = (d2 @ w2.T) * (h1 > 0)
    gradients = (features.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ delta, delta.sum(0))
    lr = .002 if step < 850 else .0008
    for w, m, v, g in zip(weights, first, second, gradients):
        m *= .9
        m += .1*g
        v *= .999
        v += .001*g*g
        w -= lr * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8)
    if step % 200 == 0:
        print(f'{step}: {np.mean(error**2):.4f}', flush=True)

path = Path(__file__).with_name('weights.json')
path.write_text(json.dumps(
    [w.astype(float).round(6).ravel().tolist() for w in weights], separators=(',', ':')) + '\n')
