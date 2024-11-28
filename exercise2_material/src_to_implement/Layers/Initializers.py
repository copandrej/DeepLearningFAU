import numpy as np

class Constant:
    def __init__(self, constant=0.1):
        self.constant = constant

    def initialize(self, weights_shape, fan_in=0, fan_out=0):
        # returns an initialized tensor of the desired shape.
        return np.full(weights_shape, self.constant)


class UniformRandom:
    def initialize(self, weights_shape, fan_in=0, fan_out=0):
        # The support of the uniform distribution is the interval [0, 1)
        return np.random.rand(weights_shape[0], weights_shape[1])

class Xavier:
    def initialize(self, weights_shape, fan_in, fan_out):
        # initialize with zero mean gausian N(0, sigma) where sigma is sqrt(2 / (fan_in + fan_out)) # lectures regularization slide 34
        return np.random.randn(weights_shape[0], weights_shape[1]) * np.sqrt(2 / (fan_in + fan_out))


class He:
    def initialize(self, weights_shape, fan_in, fan_out):
        # sigma = sqrt(2 / fan_in) # slide 35
        return np.random.randn(weights_shape[0], weights_shape[1]) * np.sqrt(2 / fan_in)
