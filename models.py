"""A fixed convolutional encoder and a learned sketch-conditioned denoiser."""
import json
import math
import random
from functools import lru_cache
from math import sqrt
from operator import mul
from pathlib import Path

SIZE = 32
STEPS = 10
GRID_SIZES = (16, 24, 32, 48, 64)
MAX_STEPS = 50
POOL_FACTOR = 4
KERNELS = (
    (0, 0, 0, 0, 1, 0, 0, 0, 0),
    (0, 0, 0, -1, 0, 1, 0, 0, 0),
    (0, -1, 0, 0, 0, 0, 0, 1, 0),
    (0, -.25, 0, -.25, 1, -.25, 0, -.25, 0),
)
TAPS = tuple(tuple((i // 3 - 1, i % 3 - 1, value)
                   for i, value in enumerate(kernel) if value) for kernel in KERNELS)
CHANNELS = len(KERNELS)
OFFSETS = (-3, 0, 3)
WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text())


def dense_rows(weights, input_size, output_size):
    return tuple(tuple(weights[index * output_size + out] for index in range(input_size))
                 for out in range(output_size))


FIRST = dense_rows(WEIGHTS[0], 46, 56)
SECOND = dense_rows(WEIGHTS[2], 56, 32)


@lru_cache(maxsize=len(GRID_SIZES))
def patch_indices(size):
    """Index each 3×3 neighborhood, repeating border pixels at the edges."""
    return tuple(
        tuple(max(0, min(size-1, y+dy))*size + max(0, min(size-1, x+dx))
              for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        for y in range(size) for x in range(size)
    )


def convolve(image, size, kernels=KERNELS):
    """A1 – Faltung mit Nullpadding und Betrag.

    Eingaben
        image: size*size normalisierte Zahlen zwischen 0 und 1, zeilenweise.
        size: Breite und Höhe des Bildes.
        kernels: vier 3×3-Kerne, jeder als Liste/Tupel mit neun Gewichten.

    Ausgabe
        Vier Listen mit jeweils size*size Zahlen. Jeder Kanal verwendet
        einen Kernel. Behalte die Bildgrösse bei, verwende ausserhalb 0
        und bilde den Betrag der gewichteten Summe.

    Beispiel
        Ein nur in der Mitte gesetztes Pixel mit Wert 1 ergibt unter dem
        Identitätskernel wieder genau dieses Pixel.
    """
    # TODO A1 – hier deinen Code einsetzen.
    padded_size = size + 2
    #add padding to square image
    image_new = []
    for i in range(padded_size):
        for j in range(padded_size):
            if i == 0 or i == (padded_size - 1):
                image_new.append(0)
            elif j == 0 or j == (padded_size - 1):
                image_new.append(0)
            else:
                index = (i - 1) * size + (j - 1)
                image_new.append(image[index])

    total = 0
    result = []
    feature_maps = []
    #mutliply oringal size by padding
    for kernel in kernels:
        for i in range(size):
            for j in range(size):
                for k in range(3):
                    for l in range(3):
                        pixel_index = (i + k) * padded_size + (j + l)
                        kernel_index = k * 3 + l
                        total += image_new[pixel_index] * kernel[kernel_index]
                result.append(abs(total))
                total = 0
        feature_maps.append(result)
        result = []
    return feature_maps
    raise NotImplementedError("A1 – convolve in models.py ergänzen.")


def pool_maps(channels, size, mode):
    """A2 – Nicht überlappendes 2×2-Pooling.

    Eingaben
        channels: Liste von Kanälen mit jeweils size*size Zahlen.
        size: gerade Seitenlänge eines Kanals.
        mode: "max" oder "average".

    Ausgabe
        Gleich viele Kanäle mit jeweils (size//2)**2 Zahlen.
        Die Fenster springen horizontal und vertikal um zwei Zellen.

    Beispiel
        Ein 2×2-Kanal [1, 2, 3, 4] ergibt bei max [[4]]
        und bei average [[2.5]].
    """
    # TODO A2 – hier deinen Code einsetzen.


    pooled_channels = []
    for channel in channels:

        result = []
        for i in range(0, size, 2):
            for j in range(0, size, 2):
                window = []
                index = i * size + j
                window.append(channel[index])
                window.append(channel[index + 1])
                window.append(channel[index + size])
                window.append(channel[index + size + 1])

                if mode == "max":
                    biggest = window[0]
                    for item in window:
                        if item > biggest:
                            biggest = item
                    result.append(biggest)

                if mode == "average":
                    total = 0
                    for item in window:
                        total += item
                    result.append(total / len(window))

        pooled_channels.append(result)
    return pooled_channels
    raise NotImplementedError("A2 – pool_maps in models.py ergänzen.")


def flatten_maps(channels):
    """A3 – Die Kanäle zellenweise in einen Vektor schreiben.

    Eingabe
        channels: vier gleich grosse, flache Merkmalskarten.

    Ausgabe
        Eine Liste in der Reihenfolge Zelle0-Kanal0, Zelle0-Kanal1, ...,
        Zelle1-Kanal0, ... . Die Reihenfolge ist Teil der Schnittstelle.

    Beispiel
        [[1, 2], [3, 4], [5, 6], [7, 8]] -> [1, 3, 5, 7, 2, 4, 6, 8].
    """
    # TODO A3 – hier deinen Code einsetzen.
    result = []
    for i in range(len(channels[0])):
        for channel in channels:
            result.append(channel[i])
    return result
    raise NotImplementedError("A3 – flatten_maps in models.py ergänzen.")


def encode(pixels, size=SIZE):
    """Verbindet deine Aufgaben A1 bis A3 mit der Oberfläche.

    pixels enthält size*size Graustufenwerte von 0 bis 255.
    Rückgabe: filters, pooled, latent.
    """
    image = [pixel / 255 for pixel in pixels]
    filters = convolve(image, size)
    pooled = pool_maps(filters, size, "max")
    embedding = pool_maps(pooled, size // 2, "average")
    latent = flatten_maps(embedding)
    return filters, pooled, latent


def interpolate(latent, y, x, side=SIZE // POOL_FACTOR):
    """Vier Merkmalswerte an einer Zwischenposition bilinear interpolieren.
    
        Eingaben
            latent: flache Liste mit side*side*4 Zahlen, Kanalreihenfolge pro Zelle.
            y, x: Position im ursprünglichen Pixelraster, darf ausserhalb liegen.
            side: Seitenlänge einer Merkmalskarte nach zweimaligem Pooling.
    
        Ausgabe
            Liste mit vier interpolierten Kanalwerten.
    
        Die Quellzentren liegen bei 1.5 + 4*k. Positionen am Rand begrenzen.
        Das GAN und die Diffusion verwenden diese Hilfsfunktion."""
    # TODO A5 – hier deinen Code einsetzen.

    

    raise NotImplementedError("A5 – interpolate in models.py ergänzen.")


def generate(latent, seed, size=SIZE, steps=STEPS):
    """Bedingte Diffusion über steps Entrauschungsschritte implementieren.
    
        Eingaben
            latent: Vektor mit (size/4)*(size/4)*4 Zahlen.
            seed: ganzzahliger Zufallsseed für reproduzierbare Ergebnisse.
            size: Bildbreite und -höhe.
            steps: Anzahl Entrauschungsschritte, 1 bis MAX_STEPS.
    
        Ausgabe
            Liste mit steps+1 Bildern. Jedes Bild ist eine Liste mit size*size
            Zahlen. Das erste Bild enthält Gaussrauschen. Fertige Pixel liegen
            zwischen -1 und 1. DDIM-Zwischenbilder dürfen diesen Bereich verlassen.
    
        Vorgegebene Bausteine
            patch_indices(size), interpolate, FIRST, SECOND, WEIGHTS und OFFSETS.
            Der Denoiser erhält 9 verrauschte Pixel, 36 Merkmalswerte und t.
            Seine Schichten haben 46 -> 56 -> 32 -> 1 Einheiten, mit ReLU
            nach den ersten zwei Schichten. Die Ausgabe schätzt das saubere Pixel.
            WEIGHTS enthält jeweils Gewichte und Bias in dieser Reihenfolge.
    
        Verwende einen lokalen random.Random(seed). Sammle jedes Zwischenbild.
        Beim DDIM-Zeitplan gilt alpha=cos(t*pi/2), sigma=sin(t*pi/2).
        Berechne aus der Schätzung das Rauschen und daraus den nächsten Zustand."""
    # TODO A10 – hier deinen Code einsetzen.
    raise NotImplementedError("A10 – generate in models.py ergänzen.")
