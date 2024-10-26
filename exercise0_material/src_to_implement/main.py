from pattern import *
from generator import *

if __name__ == "__main__":
    # Runs the all implemented classes with some example parameters

    resolution = 18
    tile_size = 3

    # Checkerboard
    checkerboard = Checker(resolution, tile_size)

    checkerboard.draw()
    checkerboard.show()

    # Circle
    circle = Circle(resolution, 50, (125, 125))
    circle.draw()
    circle.show()

    # Spectrum
    spectrum = Spectrum(resolution)
    spectrum.draw()
    spectrum.show()

    # ImageGenerator
    generator = ImageGenerator('./exercise_data/','./Labels.json', 50, [32, 32, 3], rotation=False, mirroring=False,
                             shuffle=True)
    generator.show()
