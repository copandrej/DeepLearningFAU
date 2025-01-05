import numpy as np
from .Base import BaseLayer


class Sigmoid(BaseLayer):
    def __init__(self):
        super().__init__()  # calls constructor
        self.activations = None

    def forward(self, input_tensor):
        output_tensor = 1/(1 + np.exp(-input_tensor))
        self.activations = output_tensor
        return output_tensor

    def backward(self, error_tensor):
        # error_tensor = error_tensor *. activation_function'
        output = error_tensor*(self.activations*(1 - self.activations))
        return output