from .Base import BaseLayer
import numpy as np


class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        # private property _optimizer
        self._optimizer = None
        self.gradient_weights = None

        # Initialize the weights of this layer uniformly random in he range [0, 1).
        self.weights = np.random.rand(input_size, output_size)

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    @optimizer.getter
    def optimizer(self):
        return self._optimizer

    def forward(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        This function performs the forward pass through the layer.
        :param input_tensor:
        :return:
        """
        # Mat mul the input tensor with the weights (@ is a nice numpy mat mul operator)
        # input size columns and batch size rows.
        return input_tensor @ self.weights

    def backward(self, error_tensor):
        """
        This function performs the backward pass through the layer.
        :param error_tensor:
        :return:
        """
        return self.optimizer.calculate_update(self.weights, self.gradient_weights)



