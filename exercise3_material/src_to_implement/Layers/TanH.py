import numpy as np
from .Base import BaseLayer


class TanH(BaseLayer):
    def __init__(self):
        super().__init__()  # calls constructor
        self.activations = None

    def forward(self, input_tensor):
        output_tensor = np.tanh(input_tensor)
        self.activations = output_tensor
        return output_tensor

    def backward(self, error_tensor):
        # error_tensor = error_tensor *. activation_function'
        output = error_tensor*(1 - np.power(self.activations, 2))
        return output