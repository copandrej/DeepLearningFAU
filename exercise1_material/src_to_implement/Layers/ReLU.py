import numpy as np
from .Base import BaseLayer


class ReLU(BaseLayer):
    def __init__(self):
        super().__init__()  # calls constructor
        self.input_tensor = None

    def forward(self, input_tensor):
        # activation function
        self.input_tensor = input_tensor
        tensor_for = np.maximum(input_tensor, 0)
        return tensor_for

    def backward(self, error_tensor):
        # error_tensor = error_tensor *. activation_function'
        error_tensor[self.input_tensor <= 0] = 0
        return error_tensor
