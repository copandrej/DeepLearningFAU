import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


class Checker:
    def __init__(self, resolution, tile_size):
        # Validate resolution: must be divisible by 2 * tile_size to create a complete checkerboard
        if (resolution % (2 * tile_size)) != 0:
            raise ValueError("Resolution must be divisible by 2 * tile_size. Initialization was unsuccessful.")
        else:
            # Store parameters
            self.tile_size = tile_size
            self.resolution = resolution
        # Initialize the output variable
        self.output = None

    def draw(self):
        # Define arrays for black and white tiles
        array_black = np.zeros((self.tile_size, self.tile_size))
        array_white = np.ones((self.tile_size, self.tile_size))

        # Horizontally stack tiles to form the checkerboard row patterns
        row1 = np.hstack((array_black, array_white))  # Creates: [Black, White]
        row2 = np.hstack((array_white, array_black))  # Creates: [White, Black]

        # Vertically stack to alternate the rows and form a 2x2 tile pattern
        pattern = np.vstack((row1, row2))

        # Calculate the number of times to repeat the 2x2 pattern to match resolution
        rep = np.ceil(self.resolution / self.tile_size)

        # Tile the pattern to fill the checkerboard size, then crop if larger than resolution
        checkerboard = np.tile(pattern, (round(rep), round(rep)))
        self.output = checkerboard[:self.resolution, :self.resolution]

        # Return a copy of the checkerboard array
        return self.output.copy()

    def show(self):
        # Display the checkerboard pattern as a grayscale image
        plt.imshow(self.output, cmap='gray')
        plt.axis('off')
        plt.show()


class Circle:
    def __init__(self, resolution: int, radius: int, position: Tuple[int, int]):
        # Store resolution, radius, and center position of the circle
        self.resolution = resolution
        self.radius = radius
        self.position = position

    def draw(self) -> np.ndarray:
        # Generate x and y coordinates for a grid of the specified resolution
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        X, Y = np.meshgrid(x, y)

        # Center the grid coordinates relative to the circle position
        X = X - self.position[0]
        Y = Y - self.position[1]

        # Create a boolean array indicating where pixels are within the circle radius
        self.output = np.sqrt(X ** 2 + Y ** 2) < self.radius
        return self.output.copy()

    def show(self):
        # Display the circle as a grayscale image
        plt.imshow(self.output, cmap='gray')
        plt.show()


class Spectrum:
    def __init__(self, resolution: int):
        # Store resolution for the color spectrum pattern
        self.resolution = resolution

    def draw(self) -> np.ndarray:
        # Generate x and y coordinates for a grid of the specified resolution
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        X, Y = np.meshgrid(x, y)

        # Initialize an array for RGB channels
        channels = 3
        self.output = np.zeros((self.resolution, self.resolution, channels))

        # Gradually increase the red channel from left to right
        self.output[:, :, 0] = np.arange(0, 1, 1 / self.resolution)

        # Gradually decrease the blue channel from left to right
        self.output[:, :, 2] = np.arange(1, 0, -1 / self.resolution)

        # Gradually increase the green channel from top to bottom
        self.output[:, :, 1] = np.expand_dims(np.arange(0, 1, 1 / self.resolution), axis=1)

        return self.output.copy()

    def show(self):
        # Display the color spectrum pattern
        plt.imshow(self.output)
        plt.show()
