from .Base import BaseLayer
import numpy as np


class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        # private property _optimizer
        self._optimizer = None
        self.gradient_weights = None

        # Initialize the weights of this layer uniformly random in he range [0, 1)., account + 1 for biases
        self.weights = np.random.rand(input_size + 1, output_size)

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    def initialize(self, weights_initializer, bias_initializer):
        fan_in = self.weights.shape[0] - 1  # exclude bias
        fan_out = self.weights.shape[1]
        self.weights[:-1] = weights_initializer.initialize(self.weights[:-1].shape, fan_in, fan_out)
        self.weights[-1] = bias_initializer.initialize((1, fan_out), fan_in, fan_out)

    def forward(self, input_tensor: np.ndarray) -> np.ndarray:
        # Add a column of ones to the input tensor for the bias
        bias_column = np.ones((input_tensor.shape[0], 1))
        input_tensor_with_bias = np.hstack((input_tensor, bias_column))
        self.input_tensor = input_tensor_with_bias
        return input_tensor_with_bias @ self.weights

    def backward(self, error_tensor):
        self.gradient_weights = self.input_tensor.T @ error_tensor

        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)

        # Return the error tensor for the previous layer, excluding the bias column
        return error_tensor @ self.weights[:-1].T
