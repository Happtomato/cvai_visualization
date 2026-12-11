"""Train recognition_weights.json from reproducible synthetic doodles.

Requires NumPy and Pillow for training. The app's inference uses the standard library.
"""
import json
import math
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import GRID_SIZES, encode
from recognition import CLASSES, WEIGHT_PATH, recognition_features

SIDE = 96


def doodle(kind, rng):
    image = Image.new("L", (SIDE, SIDE))
    pen = ImageDraw.Draw(image)
    width = rng.randint(2, 7)
    ink = rng.randint(185, 255)
    cx, cy = rng.uniform(41, 55), rng.uniform(40, 55)
    scale = rng.uniform(.58, 1.04)
    angle = rng.uniform(-.29, .29)
    stretch_x = rng.uniform(.79, 1.20)
    stretch_y = rng.uniform(.82, 1.17)

    def point(x, y):
        x, y = x*scale*stretch_x, y*scale*stretch_y
        return (cx+x*math.cos(angle)-y*math.sin(angle),
                cy+x*math.sin(angle)+y*math.cos(angle))

    def line(points, thickness=None):
        pen.line([point(*p) for p in points], fill=ink, width=thickness or width, joint="curve")

    def arc(x, y, rx, ry, a=0, b=math.tau, tilt=0):
        points = []
        for i in range(46):
            t = a+(b-a)*i/45
            px, py = rx*math.cos(t), ry*math.sin(t)
            points.append((x+px*math.cos(tilt)-py*math.sin(tilt), y+px*math.sin(tilt)+py*math.cos(tilt)))
        line(points)

    def dot(x, y, radius):
        x, y = point(x, y)
        radius *= scale
        pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill=ink)

    eye_gap = rng.uniform(8, 16)
    if kind == 0:
        if rng.random() < .77:
            arc(0, 0, rng.uniform(26, 35), rng.uniform(26, 35))
        for x in (-eye_gap, eye_gap):
            if rng.random() < .74:
                dot(x, rng.uniform(-13, -7), rng.uniform(1.8, 4.5))
            else:
                line([(x, -14), (x, -6)])
        smile = rng.uniform(9, 22)
        arc(0, rng.uniform(0, 8), smile, rng.uniform(6, 15), rng.uniform(-.1, .35),
            math.pi-rng.uniform(-.1, .35))
        if rng.random() < .16:
            line([(-smile, 4), (smile, 4)], max(1, width//2))
    elif kind == 1:
        long_ears = rng.uniform(28, 40)
        if rng.random() < .26:
            arc(0, 0, 27, 24)
            for side in (-1, 1):
                line([(side*12, -19), (side*24, -long_ears), (side*26, -12)])
        else:
            line([(-25, -2), (-25, -long_ears), (-9, -20), (9, -20),
                  (24, -long_ears+rng.uniform(-4, 3)), (26, -2), (24, 13),
                  (16, 21), (0, 25), (-15, 21), (-23, 14), (-25, -2)])
        for side in (-1, 1):
            dot(side*eye_gap*.82, rng.uniform(-7, 1), rng.uniform(1.5, 4))
            if rng.random() < .84:
                line([(side*14, 8), (side*37, 2)], max(1, width-1))
                line([(side*14, 12), (side*37, 17)], max(1, width-1))
        if rng.random() < .66:
            line([(-4, 5), (4, 5), (0, 10), (-4, 5)], max(1, width-1))
        if rng.random() < .35:
            arc(-4, 12, 4, 4, 0, math.pi)
            arc(4, 12, 4, 4, 0, math.pi)
    elif kind == 2:
        arc(0, 0, rng.uniform(17, 25), rng.uniform(18, 26))
        arc(0, 2, rng.uniform(32, 42), rng.uniform(6, 14), -.4, rng.uniform(3.8, 5.8), rng.uniform(-.55, .22))
        if rng.random() < .4:
            for x, y in [(-27, -24), (28, 22)]:
                line([(x-2, y), (x+2, y)], 2)
                line([(x, y-2), (x, y+2)], 2)
    elif kind == 3:
        line([(-38, 19), (-27, 18), (-19, 10), (-13, -2), (-7, -14),
              (4, -23), (17, -26), (28, -23), (36, -16), (38, -10),
              (29, -15), (21, -15), (15, -10), (13, -2), (17, 8), (25, 15), (38, 19)])
        if rng.random() < .74:
            line([(x, 27+rng.uniform(-3, 3)) for x in range(-36, 39, 9)])
        if rng.random() < .20:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif kind == 4:
        peak = rng.uniform(-32, -15)
        left = rng.uniform(-22, -8)
        points = [(-37, 24), (left, peak), (13, rng.uniform(-1, 7))]
        if rng.random() < .79:
            points.append((rng.uniform(16, 24), rng.uniform(-19, -8)))
        points.append((37, 24))
        if rng.random() < .69:
            points.append(points[0])
        line(points)
        if rng.random() < .62:
            line([(left-7, peak+15), (left, peak+20), (left+8, peak+14)], max(1, width-1))
        if rng.random() < .5:
            arc(25, -22, 6, 6)
    else:
        other = rng.randrange(7)
        if other == 0:
            count = rng.randint(3, 6)
            points = [(30*math.cos(t*math.tau/count), 30*math.sin(t*math.tau/count))
                      for t in range(count)]
            line(points+[points[0]])
        elif other == 1:
            arc(0, 0, rng.uniform(17, 36), rng.uniform(17, 33))
        elif other == 2:
            line([(rng.uniform(-34, 34), rng.uniform(-34, 34)) for _ in range(rng.randint(2, 8))])
        elif other == 3:
            line([(-27, -7), (-26, -20), (-17, -26), (-6, -24), (0, -15), (8, -24),
                  (19, -26), (28, -20), (29, -8), (22, 5), (0, 27), (-22, 5), (-27, -7)])
        elif other == 4:
            font = ImageFont.load_default(size=rng.randint(36, 61))
            pen.text((cx, cy), rng.choice("ABDEFGHJKLMOPQRSUVWZ2479"), fill=ink, font=font, anchor="mm")
        elif other == 5:
            for _ in range(rng.randint(3, 10)):
                dot(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(2, 7))
        else:
            arc(0, -21, 9, 9)
            line([(0, -12), (0, 14), (-15, 34)])
            line([(0, 14), (17, 34)])
            line([(-20, -1), (0, 2), (21, -4)])
    return image


def dataset(count, seed):
    rng = Random(seed)
    features, labels = [], []
    choices = [16, 24, 32, 32, 32, 48, 64]
    for label in range(len(CLASSES)):
        for _ in range(count):
            size = rng.choice(choices)
            image = doodle(label, rng).resize((size, size), Image.Resampling.BOX)
            pixels = np.asarray(image).ravel().tolist()
            features.append(recognition_features(encode(pixels, size)[2], size))
            labels.append(label)
    return np.array(features, np.float32), np.array(labels)


def train():
    x, labels = dataset(950, 921)
    validation, expected = dataset(140, 53751)
    rng = np.random.default_rng(996)
    width = 40
    params = [rng.normal(0, np.sqrt(2/x.shape[1]), (x.shape[1], width)).astype(np.float32),
              np.zeros(width, np.float32),
              rng.normal(0, np.sqrt(2/width), (width, len(CLASSES))).astype(np.float32),
              np.zeros(len(CLASSES), np.float32)]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    best, best_params = 0, None
    for epoch in range(38):
        for ids in np.array_split(rng.permutation(len(x)), 45):
            step += 1
            w, b, v, c = params
            features = x[ids]
            hidden = np.maximum(features @ w + b, 0)
            logits = hidden @ v + c
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(ids)), labels[ids]] -= 1
            error = probs / len(ids)
            delta = (error @ v.T) * (hidden > 0)
            gradients = [features.T @ delta + .0002*w, delta.sum(0),
                         hidden.T @ error + .0002*v, error.sum(0)]
            for p, m, q, g in zip(params, first, second, gradients):
                m *= .9
                m += .1*g
                q *= .999
                q += .001*g*g
                p -= .002 * (m/(1-.9**step)) / (np.sqrt(q/(1-.999**step)) + 1e-8)
        prediction = (np.maximum(validation @ params[0] + params[1], 0) @ params[2] + params[3]).argmax(axis=1)
        accuracy = np.mean(prediction == expected)
        if accuracy > best:
            best = accuracy
            best_params = [p.copy() for p in params]
    print(f"Synthetic holdout accuracy: {best:.1%}")
    w, b, v, c = best_params
    WEIGHT_PATH.write_text(json.dumps([p.astype(float).round(6).tolist() for p in [w.T, b, v.T, c]],
                                     separators=(",", ":")) + "\n")


if __name__ == "__main__":
    train()
