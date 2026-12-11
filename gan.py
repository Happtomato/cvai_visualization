"""A small conditional GAN trained on one sketch, with alternating D/G updates."""
import math
import random
from operator import mul

from models import POOL_FACTOR, SIZE, interpolate, patch_indices

UPDATES_PER_ROUND = (1, 4, 7, 10, 13, 17, 22, 28)
MAX_ROUNDS = 16


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-40, min(40, value))))


class Network:
    """One hidden layer with tanh activations and a sigmoid output."""

    def __init__(self, width, units, rng, bias=0):
        self.width = width
        self.units = units
        self.params = [rng.gauss(0, .75 / math.sqrt(width))
                       for _ in range(units * (width + 1))]
        self.params.extend(rng.gauss(0, .5 / math.sqrt(units)) for _ in range(units))
        self.params.append(bias)
        self.first = [0.] * len(self.params)
        self.second = [0.] * len(self.params)
        self.steps = 0

    def forward(self, values):
        w = self.params
        stride = self.width + 1
        hidden = [math.tanh(sum(map(mul, w[i:i+self.width], values)) + w[i+self.width])
                  for i in range(0, self.units * stride, stride)]
        offset = self.units * stride
        return (values, hidden, sigmoid(sum(map(mul, w[offset:-1], hidden)) + w[-1]))

    def backward(self, cache, delta, grad=None, inputs=0):
        """Propagate a logit gradient to parameters or to the requested input channels."""
        values, hidden, _ = cache
        w = self.params
        width = self.width
        offset = self.units * (width + 1)
        propagated = [0.] * inputs
        for unit, activation in enumerate(hidden):
            change = delta * w[offset + unit] * (1 - activation * activation)
            start = unit * (width + 1)
            if grad is not None:
                grad[offset + unit] += delta * activation
                grad[start + width] += change
                for index, value in enumerate(values):
                    grad[start + index] += change * value
            for index in range(inputs):
                propagated[index] += change * w[start + index]
        if grad is not None:
            grad[-1] += delta
        return propagated

    def apply(self, gradient, batch, rate):
        self.steps += 1
        first_correction = 1 - .9 ** self.steps
        second_correction = 1 - .999 ** self.steps
        for i, derivative in enumerate(gradient):
            derivative /= batch
            self.first[i] = .9 * self.first[i] + .1 * derivative
            self.second[i] = .999 * self.second[i] + .001 * derivative ** 2
            self.params[i] -= rate * (self.first[i] / first_correction) / (
                math.sqrt(self.second[i] / second_correction) + 1e-8)


def train_dialogue(pixels, latent, seed, size=SIZE, rounds=len(UPDATES_PER_ROUND)):
    neighborhoods = patch_indices(size)
    side = size // POOL_FACTOR
    rng = random.Random(seed)
    target = [value / 255 for value in pixels]
    foreground = [i for i, value in enumerate(target) if value > .25] or [
        i for i, value in enumerate(target) if value > 0]
    count = size ** 2
    cues = [interpolate(latent, y, x, side) for y in range(size) for x in range(size)]
    generator_input = []
    for index, cue in enumerate(cues):
        x, y = index % size, index // size
        near = [cues[max(0, min(size-1, y + dy)) * size + max(0, min(size-1, x + dx))][0]
                for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2),
                               (-2, -2), (-2, 2), (2, -2), (2, 2))]
        generator_input.append([value * 2 for value in [*cue, *near]] + [rng.gauss(0, .6)])
    generator = Network(len(generator_input[0]), 14, rng, bias=-.65)
    discriminator = Network(13, 12, rng)
    evaluation = rng.sample(range(count), 144)
    frames = []

    def patches(image, index):
        return [image[j] for j in neighborhoods[index]] + cues[index]

    for index in range(rounds):
        updates = UPDATES_PER_ROUND[min(index, len(UPDATES_PER_ROUND)-1)]
        for _ in range(updates):
            batch = rng.sample(range(count), 24) + rng.choices(foreground, k=12)
            indices = {j for i in batch for j in neighborhoods[i]}
            generated = {j: generator.forward(generator_input[j]) for j in indices}
            ink = {j: generated[j][2] for j in indices}
            d_gradient = [0.] * len(discriminator.params)
            for i in batch:
                real = discriminator.forward(patches(target, i))
                fake = discriminator.forward(patches(ink, i))
                discriminator.backward(real, real[2] - 1, d_gradient)
                discriminator.backward(fake, fake[2], d_gradient)
            discriminator.apply(d_gradient, len(batch) * 2, .008)

            # The generator receives the discriminator gradient through its image pixels.
            pixel_gradient = dict.fromkeys(indices, 0.)
            for i in batch:
                fake = discriminator.forward(patches(ink, i))
                for j, gradient in zip(neighborhoods[i], discriminator.backward(fake, fake[2] - 1, inputs=9)):
                    pixel_gradient[j] += gradient
            g_gradient = [0.] * len(generator.params)
            for j, cache in generated.items():
                value = ink[j]
                discriminator_signal = pixel_gradient[j] * value * (1 - value)
                # A reconstruction loss anchors the result to the user's single sketch.
                sketch_signal = 1.55 * (value - target[j]) * (1 + 2 * target[j])
                generator.backward(cache, discriminator_signal + sketch_signal, g_gradient)
            generator.apply(g_gradient, len(indices), .013)

        image = [generator.forward(values)[2] for values in generator_input]
        fake_score = sum(discriminator.forward(patches(image, i))[2] for i in evaluation) / len(evaluation)
        real_score = sum(discriminator.forward(patches(target, i))[2] for i in evaluation) / len(evaluation)
        frames.append({
            "pixels": [round(value, 4) for value in image],
            "fake": round(fake_score, 4),
            "real": round(real_score, 4),
            "updates": generator.steps,
        })
    return frames
