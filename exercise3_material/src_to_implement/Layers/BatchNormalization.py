import numpy as np
from .Base import BaseLayer
from .Helpers import compute_bn_gradients


class BatchNormalization(BaseLayer):
    def __init__(self, channels):
        super().__init__()
        self.trainable = True
        self.channels = channels

        # Trainable parameters
        self.weights = None  # gamma
        self.bias = None  # beta

        # For optimizer
        self.gradient_weights = None
        self.gradient_bias = None
        self.optimizer = None

        # Storing values for backward pass
        self.input_tensor = None
        self.input_tensor_shaped = None
        self.normalized = None

        # Moving averages for testing
        self.moving_mean = None
        self.moving_var = None
        self.alpha = 0.9  # Moving average decay factor (can also be set differently)

        # saving dimensions for reshaping
        self.input_tensor_shape = None

        self.batch_mean = None
        self.batch_var = None

        self.initialize()

    def initialize(self):
        self.weights = np.ones(self.channels)
        self.bias = np.zeros(self.channels)

    def reformat(self, tensor):
        if len(tensor.shape) == 4:
            # (N,C,H,W) -> (N*H*W,C)
            self.input_tensor_shape = tensor.shape
            return tensor.transpose(0, 2, 3, 1).reshape(-1, self.channels)
        else:
            # (N*H*W,C) -> (N,C,H,W)
            N, C, H, W = self.input_tensor_shape
            return tensor.reshape(N, H, W, -1).transpose(0, 3, 1, 2)

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        epsilon = 1e-11

        # Reformat if needed
        is_4d = len(input_tensor.shape) == 4
        if is_4d:
            input_tensor = self.reformat(input_tensor)

        # Store shaped input for backward pass
        self.input_tensor_shaped = input_tensor

        # Calculate batch statistics
        batch_mean = np.mean(input_tensor, axis=0)
        batch_var = np.var(input_tensor, axis=0)

        if self.testing_phase:
            normalized = (input_tensor - self.moving_mean) / np.sqrt(self.moving_var + epsilon)
        else:
            # Initialize moving averages with first batch if not initialized
            if self.moving_mean is None:
                self.moving_mean = batch_mean
                self.moving_var = batch_var
            else:
                # Update moving averages
                self.moving_mean = self.alpha * self.moving_mean + (1 - self.alpha) * batch_mean
                self.moving_var = self.alpha * self.moving_var + (1 - self.alpha) * batch_var

            # Store batch statistics for backward pass
            self.batch_mean = batch_mean
            self.batch_var = batch_var

            # Normalize using batch statistics
            normalized = (input_tensor - batch_mean) / np.sqrt(batch_var + epsilon)
            self.normalized = normalized

        # use weights and bias to scale and shift the normalized input
        output = normalized * self.weights + self.bias

        # Reformat back if needed
        if is_4d:
            output = self.reformat(output)

        return output

    def backward(self, error_tensor):
        is_4d = len(error_tensor.shape) == 4
        if is_4d:
            error_tensor = self.reformat(error_tensor)

        # Compute gradients for weights and bias
        self.gradient_weights = np.sum(error_tensor * self.normalized, axis=0)
        self.gradient_bias = np.sum(error_tensor, axis=0)

        # Using compute_bn_gradients to get gradients for input
        gradient_output = compute_bn_gradients(
            error_tensor,
            self.input_tensor_shaped,
            self.weights,
            self.batch_mean,
            self.batch_var
        )

        # Check if optimizer is set
        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)
            self.bias = self.optimizer.calculate_update(self.bias, self.gradient_bias)

        # Reformat
        if is_4d:
            gradient_output = self.reformat(gradient_output)

        return gradient_output

'''
import numpy as np
from .Helpers import compute_bn_gradients
from .Base import BaseLayer

class BatchNormalization(BaseLayer):
    def __init__(self, channels):
        super().__init__()
        self.trainable = True
        self.channels = channels

        self.weights = None
        self.beta = None

        self.gradient_weights = None
        self.gradient_bias = None
        self.optimizer_weights = None
        self.optimizer_beta = None

        self.batch_mean = None
        self.batch_var = None

        self.input_tensor = None
        self.normalized = None

        self.moving_mean = None
        self.moving_var = None
        self.alpha = 0.9 # Moving average decay factor

        self.initialize()

    def initialize(self):
        self.weights = np.ones(self.channels)
        self.beta = np.zeros(self.channels)

    def reformat(self, tensor):
        if len(tensor.shape) == 4:

            N, C, H, W = tensor.shape
            input_reshaped = tensor.transpose(0, 2, 3, 1).reshape(-1, C)
            return input_reshaped
            #N, C, H, W = tensor.shape
            #return tensor.reshape(N, -1)  # (N, C*H*W)
        else:
            N = tensor.shape[0]
            return tensor.reshape(N, self.channels, -1, -1)  # For 2D tensor (vector-like) to image-like

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        epsilon = 1e-11

        is4d = len(input_tensor.shape) == 4

        if len(input_tensor.shape) == 4:
            input_reshaped = self.reformat(input_tensor)
        else:
            input_reshaped = input_tensor

        # mean and var for the batch
        batch_mean = np.mean(input_reshaped, axis=0)
        batch_var = np.var(input_reshaped, axis=0)

        if self.testing_phase:
            # Moving avg for testing
            self.normalized = (input_reshaped - self.moving_mean) / np.sqrt(self.moving_var + epsilon)
        else:
            # Initialize moving averages if not done yet
            if self.moving_mean is None:
                self.moving_mean = batch_mean
                self.moving_var = batch_var
            else:
                # Update moving averages
                self.moving_mean = self.alpha * self.moving_mean + (1 - self.alpha) * batch_mean
                self.moving_var = self.alpha * self.moving_var + (1 - self.alpha) * batch_var

            # Normalize using batch statistics
            self.normalized = (input_reshaped - batch_mean) / np.sqrt(batch_var + epsilon)
            # self.normalized = normalized

            # Store batch statistics for backward pass
            self.batch_mean = batch_mean
            self.batch_var = batch_var

        output = self.normalized * self.weights + self.beta

        if is4d:
            # Reshape back to image input (N*H*W, C) -> (N, C, H, W)
            output = self.reformat(output)

        return output

    def backward(self, error_tensor):
        epsilon = 1e-11
        is4d = len(error_tensor.shape) == 4

        if is4d:
            error_tensor = self.reformat(error_tensor)
            input_tensor = self.reformat(self.input_tensor)
        else:
            error_tensor = error_tensor
            input_tensor = self.input_tensor

        # Compute gradients with respect to weights and beta
        grad_weights = np.sum(error_tensor * self.normalized, axis=0)
        grad_beta = np.sum(error_tensor, axis=0)

        if self.optimizer_weights is not None:
            self.weights = self.optimizer_weights.calculate_update(self.weights, grad_weights)
        if self.optimizer_beta is not None:
            self.beta = self.optimizer_beta.calculate_update(self.beta, grad_beta)

        # Compute gradients with respect to inputs using helper function
        grad_input = compute_bn_gradients(error_tensor, input_tensor, self.weights,
                                          np.mean(input_tensor, axis=0), np.var(input_tensor, axis=0))

        if len(grad_input.shape) == 4:  # Reformat back to image-like
            grad_input = self.reformat(grad_input)

        return grad_input
'''