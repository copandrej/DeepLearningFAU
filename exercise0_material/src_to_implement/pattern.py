import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

class Checker:
    def __init__(self, resolution, tile_size):
        # Check resolution
        if (resolution % (2 * tile_size)) != 0:
            raise ValueError("Resolution must be divisible by 2 * tile_size. Initialisation was not successfull")
        else:
            # Save the parameters
            self.tile_size = tile_size
            self.resolution = resolution
        # create the variable output
        self.output = None

    def draw(self):
        # Arrays for black and white
        array_black = np.zeros((self.tile_size, self.tile_size))
        array_white = np.ones((self.tile_size, self.tile_size))

        # Horizontal Stacking
        row1 = np.hstack((array_black, array_white))  # Erstellt: [Schwarz, Weiß]
        row2 = np.hstack((array_white, array_black))  # Erstellt: [Weiß, Schwarz]

        # Vertical Stacking
        pattern = np.vstack((row1, row2))

        # Number of repetitions
        rep = np.ceil(self.resolution / self.tile_size)
        # possible solution
        checkerboard = np.tile(pattern, (round(rep), round(rep)))
        # we have to cut it, because maybe it's too big
        self.output = checkerboard[:self.resolution, :self.resolution]

        # Give a copy of the output back
        return self.output.copy()

    def show(self):
        # Show checkerboard
        plt.imshow(self.output, cmap='gray')
        plt.axis('off')
        plt.show()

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
