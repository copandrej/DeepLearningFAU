import numpy as np
from .Base import BaseLayer


class SoftMax(BaseLayer):
    def __init__(self):
        super().__init__()  # calls constructor

    def forward(self, input_tensor):
        # activation function
        tensor_for = np.maximum(input_tensor, 0)
        return tensor_for

    def backward(self, error_tensor):
        # Derivative of activation function
        relu_derivative = np.where(self.input_tensor > 0, 1, 0)
        # Multiply with error_tensor
        tensor_back = error_tensor * relu_derivative
        return tensor_back