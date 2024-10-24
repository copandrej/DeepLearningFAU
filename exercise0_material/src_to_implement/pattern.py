import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


class Circle:
    def __init__(self, resolution: int, radius: int, position: Tuple[int, int]):
        self.resolution = resolution
        self.radius = radius
        self.position = position

    def draw(self) -> np.ndarray:
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        X, Y = np.meshgrid(x, y)
        X = X - self.position[0]
        Y = Y - self.position[1]
        self.output = np.sqrt(X ** 2 + Y ** 2) < self.radius
        return self.output.copy()

    def show(self):
        # im show gray scale
        plt.imshow(self.output, cmap='gray')
        plt.show()


class Spectrum:
    def __init__(self, resolution: int):
        self.resolution = resolution

    def draw(self) -> np.ndarray:
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        X, Y = np.meshgrid(x, y)
        channels = 3
        self.output = np.zeros((self.resolution, self.resolution, channels))
        self.output[:, :, 0] = np.arange(0, 1, 1 / self.resolution)
        self.output[:, :, 2] = np.arange(1, 0, -1 / self.resolution)
        self.output[:, :, 1] = np.expand_dims(np.arange(0, 1, 1 / self.resolution), axis=1)
        return self.output.copy()

    def show(self):
        plt.imshow(self.output)
        plt.show()
