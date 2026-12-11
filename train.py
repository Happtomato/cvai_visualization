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



def train(examples=1600, updates=1150, seed=1932):
    """A11 – Den lokalen Denoiser trainieren.

    Eingaben
        examples: Anzahl synthetischer Bilder aus drawing().
        updates: Anzahl Optimierungsschritte.
        seed: reproduzierbarer Zufallsseed.

    Ausgabe
        weights.json mit sechs flachen Listen für Gewichte/Bias:
        W1 [46*56], b1 [56], W2 [56*32], b2 [32], W3 [32], b3 [1].
        Matrizen werden zeilenweise als [Eingang][Ausgang] gespeichert.

    Erzeuge 32×32-Zielbilder und passende CNN-Merkmale.
    Verrausche Zielpixel bei verschiedenen Zeiten t. Ein Trainingsbeispiel
    besteht aus 9 verrauschten Pixeln, 36 Merkmalswerten und t.
    Das Netz 46 -> 56 -> 32 -> 1 soll den sauberen Mittelpunkt vorhersagen.
    Verwende ReLU in den zwei versteckten Schichten und einen quadratischen
    Rekonstruktionsfehler. Speichere deine trainierten Parameter als JSON.
    NumPy und Pillow werden für dieses Trainingsskript benötigt.
    """
    # TODO A11 – hier deinen Code einsetzen.
    raise NotImplementedError("A11 – train in train.py ergänzen.")


if __name__ == "__main__":
    train()
