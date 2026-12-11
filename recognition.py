"""Classify sketch embeddings with a small learned head."""
import json
import math
from operator import mul
from pathlib import Path

from models import CHANNELS, POOL_FACTOR, interpolate

CLASSES = ("Smiley", "Katze", "Saturn", "Welle", "Berg", "Andere Form")
CANONICAL_SIDE = 8
WEIGHT_PATH = Path(__file__).with_name("recognition_weights.json")


def recognition_features(latent, size):
    """Center and resample the actual CNN embedding to the head's fixed input size."""
    side = size // POOL_FACTOR
    occupied = [divmod(i, side) for i in range(side**2) if latent[i*CHANNELS] >= .13]
    if not occupied:
        return [0.] * (CANONICAL_SIDE**2 * CHANNELS)
    rows, cols = zip(*occupied)
    cy = (min(rows) + max(rows)) / 2
    cx = (min(cols) + max(cols)) / 2
    span = max(max(rows)-min(rows)+1, max(cols)-min(cols)+1, 2)
    padded_side = side+2
    padded = [0.] * (padded_side**2 * CHANNELS)
    for row in range(side):
        start = CHANNELS*((row+1)*padded_side+1)
        padded[start:start+side*CHANNELS] = latent[row*side*CHANNELS:(row+1)*side*CHANNELS]
    factor = span / (CANONICAL_SIDE-2)
    mid = (CANONICAL_SIDE-1) / 2
    return [
        value
        for y in range(CANONICAL_SIDE)
        for x in range(CANONICAL_SIDE)
        for value in interpolate(
            padded, ((y-mid)*factor + cy + 1)*POOL_FACTOR + 1.5,
            ((x-mid)*factor + cx + 1)*POOL_FACTOR + 1.5, padded_side,
        )
    ]


class SketchClassifier:
    def __init__(self, path=WEIGHT_PATH):
        weights = json.loads(path.read_text())
        self.hidden_w, self.hidden_b, self.output_w, self.output_b = weights

    def predict(self, pixels, latent, size):
        if not any(pixels):
            return {"state": "empty", "label": None, "scores": []}
        if sum(pixels) < 3*255*(size/32)**2:
            return {"state": "uncertain", "label": None, "scores": []}
        features = recognition_features(latent, size)
        hidden = [max(0, sum(map(mul, row, features))+bias)
                  for row, bias in zip(self.hidden_w, self.hidden_b)]
        logits = [sum(map(mul, row, hidden))+bias
                  for row, bias in zip(self.output_w, self.output_b)]
        peak = max(logits)
        probabilities = [math.exp(logit-peak) for logit in logits]
        total = sum(probabilities)
        scores = sorted(zip(CLASSES, (item/total for item in probabilities)),
                        key=lambda item: item[1], reverse=True)
        label, score = scores[0]
        uncertain = label == CLASSES[-1] or score < .66 or score-scores[1][1] < .22
        return {
            "state": "uncertain" if uncertain else "recognized",
            "label": None if uncertain else label,
            "scores": [{"label": name, "score": round(value, 4)} for name, value in scores],
        }
