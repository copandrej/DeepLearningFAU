import numpy as np
from scipy.signal import correlate2d, correlate
from .Base import BaseLayer
from .Initializers import *
import copy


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
        self._optimizer_weights = copy.deepcopy(optimizer)
        self._optimizer_bias = copy.deepcopy(optimizer)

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

    '''
    def _pad_input(self, input_tensor):
        # zero-padding
        # Padding for 2D convolution ist nicht richtig implementiert. Da möglicherweise 2 angefügt werden müssen
        if self.is_2d:
            # Padding for 2D convolution
            pad_y = self.convolution_shape[1] // 2 # bei 2.5 links 2 rechts 3 ((convolution_shape[1]-1)//2) // +% für links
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
    '''

    def _pad_input(self, input_tensor):
        # zero-padding
        # Padding for 2D convolution ist nicht richtig implementiert. Da möglicherweise 2 angefügt werden müssen
        if self.is_2d:
            # Padding for 2D convolution
            pad_y = (self.convolution_shape[1]-1) // 2  # sometimes we have to add 1 on left and 2 on right for example
            pad_x = (self.convolution_shape[2]-1) // 2
            padded = np.pad(input_tensor,
                            ((0, 0), (0, 0), (pad_y, pad_y+(self.convolution_shape[1]-1)%2), (pad_x, pad_x+(self.convolution_shape[2]-1)%2)),
                            mode='constant')# Add extra padding on the right/bottom if the convolution kernel has an odd size
        else:
            pad_y = (self.convolution_shape[1]-1) // 2
            padded = np.pad(input_tensor,
                            ((0, 0), (0, 0), (pad_y, pad_y+(self.convolution_shape[1]-1)%2)),
                            mode='constant') # Add extra padding on the right/bottom if the convolution kernel has an odd size
        return padded

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        padded_input = self._pad_input(input_tensor)

        if self.is_2d:
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * ((self.convolution_shape[1]-1) // 2) + (self.convolution_shape[1]-1)%2 - self.convolution_shape[1]) //
                self.stride_shape[0]+1,  # height
                (input_tensor.shape[3] + 2 * ((self.convolution_shape[2]-1) // 2) + (self.convolution_shape[2]-1)%2 - self.convolution_shape[2]) //
                self.stride_shape[1]+1  # width
            )  # assymetrisch beachten
            output = np.zeros(output_shape)

            # Perform convolution
            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros((output_shape[2], output_shape[3]))

                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = correlate(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        # Apply stride
                        conv_result += conv[::self.stride_shape[0], ::self.stride_shape[1]]

                    # Add bias and store result
                    output[b, k] = conv_result + self.bias[k]

        else:
            # Handle 1D convolution separately
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * ((self.convolution_shape[1]-1) // 2) + (self.convolution_shape[1]-1)%2 - self.convolution_shape[1]) //
                self.stride_shape[0]+1  # spatial dimension
            )  # assymetrisch beachten
            output = np.zeros(output_shape)

            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros(output_shape[2])

                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = correlate(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        # Apply stride
                        conv_result += conv[::self.stride_shape[0]]

                    output[b, k] = conv_result + self.bias[k]

        self.output_tensor = output
        return output

    '''
    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        padded_input = self._pad_input(input_tensor)

        if self.is_2d:
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * (self.convolution_shape[1] // 2) - self.convolution_shape[1]) //
                self.stride_shape[0] + 1,  # height
                (input_tensor.shape[3] + 2 * (self.convolution_shape[2] // 2) - self.convolution_shape[2]) //
                self.stride_shape[1] + 1  # width
            ) # assymetrisch beachten
            output = np.zeros(output_shape)

            # Perform convolution
            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros((output_shape[2], output_shape[3]))

                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = correlate2d(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        # Apply stride
                        conv_result += conv[::self.stride_shape[0], ::self.stride_shape[1]]

                    # Add bias and store result
                    output[b, k] = conv_result + self.bias[k]

        else:
            # Handle 1D convolution separately
            output_shape = (
                input_tensor.shape[0],  # batch
                self.num_kernels,  # kernels
                (input_tensor.shape[2] + 2 * (self.convolution_shape[1] // 2) - self.convolution_shape[1]) //
                self.stride_shape[0] + 1  # spatial dimension
            )# assymetrisch beachten
            output = np.zeros(output_shape)

            for b in range(input_tensor.shape[0]):  # batch
                for k in range(self.num_kernels):  # kernels
                    conv_result = np.zeros(output_shape[2])

                    for c in range(input_tensor.shape[1]):  # channels
                        # Correlate and stride
                        conv = correlate(
                            padded_input[b, c],
                            self.weights[k, c],
                            mode='valid'
                        )
                        # Apply stride
                        conv_result += conv[::self.stride_shape[0]]

                    output[b, k] = conv_result + self.bias[k]

        self.output_tensor = output
        return output
    '''

    def backward(self, error_tensor):
        raise NotImplementedError("Convolutional layer backward pass not implemented")
