import numpy as np
import scipy.signal
from .Base import BaseLayer
from .Initializers import *


class Conv(BaseLayer):
    def __init__(self, stride_shape, convolution_shape: tuple, num_kernels: int):
        super().__init__()

        # handle stride shape
        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape,) * (len(convolution_shape) - 1)
        else:
            self.stride_shape = stride_shape

        self.convolution_shape = convolution_shape
        self.num_kernels = num_kernels
        self.trainable = True

        # 1D or 2D convolution
        self.is_2d = len(convolution_shape) == 3

        # Initialize weights and biases randomly in [0, 1) for each type of convolution
        if self.is_2d:
            self.weights = np.random.rand(num_kernels, convolution_shape[0],
                                          convolution_shape[1], convolution_shape[2])
        else:
            self.weights = np.random.rand(num_kernels, convolution_shape[0],
                                          convolution_shape[1])

        self.bias = np.random.rand(num_kernels)

        # Optimizer (properties)
        self._optimizer_weights = None
        self._optimizer_bias = None

        # Gradient (properties)
        self._gradient_weights = None
        self._gradient_bias = None

        # Input and output tracking
        self.input_tensor = None
        self.output_tensor = None

    @property
    def optimizer(self):
        return self._optimizer_weights

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer_weights = optimizer
        self._optimizer_bias = optimizer

    @property
    def gradient_weights(self):
        return self._gradient_weights

    @property
    def gradient_bias(self):
        return self._gradient_bias

    @gradient_weights.setter
    def gradient_weights(self, gradient):
        self._gradient_weights = gradient

    @gradient_bias.setter
    def gradient_bias(self, gradient):
        self._gradient_bias = gradient

    def initialize(self, weights_initializer, bias_initializer):
        # Compute fan_in and fan_out for weight initialization
        if self.is_2d:
            fan_in = self.convolution_shape[0] * self.convolution_shape[1] * self.convolution_shape[2]
            fan_out = self.num_kernels * self.convolution_shape[1] * self.convolution_shape[2]
        else:
            fan_in = self.convolution_shape[0] * self.convolution_shape[1]
            fan_out = self.num_kernels * self.convolution_shape[1]

        # Reinitialize weights and biases
        self.weights = weights_initializer.initialize(self.weights.shape, fan_in, fan_out)
        self.bias = bias_initializer.initialize(self.bias.shape, fan_in, fan_out)

    def _pad_input(self, input_tensor):
        # zero-paddin
        if self.is_2d:
            # Padding for 2D convolution
            pad_y = self.convolution_shape[1] // 2
            pad_x = self.convolution_shape[2] // 2
            padded = np.pad(input_tensor,
                            ((0, 0), (0, 0), (pad_y, pad_y), (pad_x, pad_x)),
                            mode='constant')
        else:
            pad_y = self.convolution_shape[1] // 2
            padded = np.pad(input_tensor,
                            ((0, 0), (0, 0), (pad_y, pad_y)),
                            mode='constant')
        return padded

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        padded_input = self._pad_input(input_tensor)

        # Determine output shape
        if self.is_2d:
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * (self.convolution_shape[1] // 2) - self.convolution_shape[1]) //
                self.stride_shape[0] + 1,  # height
                (input_tensor.shape[3] + 2 * (self.convolution_shape[2] // 2) - self.convolution_shape[2]) //
                self.stride_shape[1] + 1  # width
            )
            output = np.zeros(output_shape)

            # 2D convolution for each kernel
            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros((output_shape[2], output_shape[3]))

                    # Compute correlation for each channel and sum
                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = scipy.signal.correlate2d(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        conv_result += conv[::self.stride_shape[0], ::self.stride_shape[1]]

                    # Add bias and store result
                    output[b, k] = conv_result + self.bias[k]

        else:
            # 1D convolution
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * (self.convolution_shape[1] // 2) - self.convolution_shape[1]) //
                self.stride_shape[0] + 1  # spatial dimension
            )
            output = np.zeros(output_shape)

            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros(output_shape[2])

                    # Compute correlation for each channel and sum
                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = scipy.signal.correlate(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        conv_result += conv[::self.stride_shape[0]]

                    # Add bias and store result
                    output[b, k] = conv_result + self.bias[k]

        self.output_tensor = output
        return output

    def backward(self, error_tensor):
        raise NotImplementedError("Convolutional layer backward pass not implemented")
