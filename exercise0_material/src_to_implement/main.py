from pattern import *

if __name__ == "__main__":
    resolution = 250
    tile_size = 25

    checkerboard = Checker(resolution, tile_size)

    checkerboard.draw()
    checkerboard.show()

    circle = Circle(resolution, 50, (125, 125))
    circle.draw()
    circle.show()

    spectrum = Spectrum(resolution)
    spectrum.draw()
    spectrum.show()
