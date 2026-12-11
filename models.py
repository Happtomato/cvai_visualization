"""A fixed convolutional encoder and a learned sketch-conditioned denoiser."""
import json
import math
import random
from functools import lru_cache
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


def encode(pixels, size=SIZE):
    """Return same-size filter maps, half-size maps, and the flattened embedding."""
    image = [p / 255 for p in pixels]

    def sample(y, x):
        return image[y * size + x] if 0 <= x < size and 0 <= y < size else 0

    filters = [[abs(sum(sample(y + dy, x + dx) * weight for dy, dx, weight in taps))
                for y in range(size) for x in range(size)] for taps in TAPS]

    def pool(channels, size, reduce):
        return [[reduce(values[i], values[i+1], values[i+size], values[i+size+1])
                 for y in range(0, size, 2) for x in range(0, size, 2)
                 for i in (y*size+x,)] for values in channels]

    pooled = pool(filters, size, max)
    embedding = pool(pooled, size // 2, lambda a, b, c, d: (a+b+c+d)*.25)
    latent = [value for point in zip(*embedding) for value in point]
    return filters, pooled, latent


def interpolate(latent, y, x, side=SIZE // POOL_FACTOR):
    center = (POOL_FACTOR - 1) / 2
    row = max(0, min(side-1, (y-center)/POOL_FACTOR))
    col = max(0, min(side-1, (x-center)/POOL_FACTOR))
    y0, x0 = int(row), int(col)
    y1, x1 = min(y0+1, side-1), min(x0+1, side-1)
    u, v = row-y0, col-x0
    return [
        (latent[(y0*side+x0)*CHANNELS+c]*(1-v) + latent[(y0*side+x1)*CHANNELS+c]*v)*(1-u)
        + (latent[(y1*side+x0)*CHANNELS+c]*(1-v) + latent[(y1*side+x1)*CHANNELS+c]*v)*u
        for c in range(CHANNELS)
    ]


def generate(latent, seed, size=SIZE, steps=STEPS):
    """Sample a clean ink image with deterministic DDIM updates from Gaussian noise."""
    patches = patch_indices(size)
    side = size // POOL_FACTOR
    rng = random.Random(seed)
    image = [rng.gauss(0, 1) for _ in range(size*size)]
    frames = [[round(value, 4) for value in image]]
    # The condition is constant over time, so its first-layer projection is computed once.
    conditioning = []
    for y in range(size):
        for x in range(size):
            cue = [value for dy in OFFSETS for dx in OFFSETS
                   for value in interpolate(latent, y+dy, x+dx, side)]
            conditioning.append([b + sum(map(mul, w[9:45], cue))
                                 for w, b in zip(FIRST, WEIGHTS[1])])
    first_patch = [row[:9] for row in FIRST]

    for step in range(steps, 0, -1):
        t = step / steps
        angle = t * math.pi / 2
        next_angle = (step-1) / steps * math.pi / 2
        alpha, sigma = math.cos(angle), math.sin(angle)
        next_alpha, next_sigma = math.cos(next_angle), math.sin(next_angle)
        time_bias = [w[-1]*t for w in FIRST]
        updated = []
        for pixel, (indices, cues) in enumerate(zip(patches, conditioning)):
            patch = [image[i] for i in indices]
            h1 = [max(0, sum(map(mul, w, patch)) + c + bias)
                  for w, c, bias in zip(first_patch, cues, time_bias)]
            h2 = [max(0, sum(map(mul, w, h1)) + bias) for w, bias in zip(SECOND, WEIGHTS[3])]
            clean = max(-1, min(1, sum(map(mul, WEIGHTS[4], h2)) + WEIGHTS[5][0]))
            noise = (image[pixel] - alpha*clean) / sigma
            updated.append(next_alpha*clean + next_sigma*noise)
        image = updated
        frames.append([round(value, 4) for value in image])
    return frames
