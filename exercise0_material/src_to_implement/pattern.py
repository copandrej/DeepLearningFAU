import numpy as np
import matplotlib.pyplot as plt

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