import numpy as np
from .Base import BaseLayer
from .FullyConnected import FullyConnected
from .Sigmoid import Sigmoid
from .TanH import TanH
import copy


class RNN(BaseLayer):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.trainable = True
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Initialize state and activation placeholders
        self.hidden_state = None
        self.prev_hidden_state = None

        # Initialize the layers and activation functions
        self.fully_conn_1 = FullyConnected(hidden_size + input_size, hidden_size)
        self.fully_conn_2 = FullyConnected(hidden_size, output_size)
        self.sigmoid = Sigmoid()
        self.tanH = TanH()

        # Initialize error tensors and optimizer placeholders
        self.error_tensor_h = None
        self._optimizer = None
        self.optimizer2 = None

        # Set flag
        self._memorize = False

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = copy.deepcopy(optimizer)
        self.optimizer2 = optimizer

    # Weights property (getter and setter)
    @property
    def weights(self):
        return self.fully_conn_1.weights

    @weights.setter
    def weights(self, weights):
        self.fully_conn_1.weights = weights

    # Gradient weights property (getter and setter)
    @property
    def gradient_weights(self):
        return self.fully_conn_1.gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, value):
        self.fully_conn_1.gradient_weights = value

    # Memorize property (getter and setter)
    @property
    def memorize(self):
        return self._memorize

    @memorize.setter
    def memorize(self, state):
        self._memorize = state


    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        self.hidden_state = np.zeros((batch_size + 1, self.hidden_size))
        output = np.zeros((batch_size, self.output_size))

        # Ensure previous hidden state is remembered if needed
        if self.memorize:
            self.hidden_state[0] = self.prev_hidden_state
        else:
            self.hidden_state.fill(0)  # Clear previous hidden states

        # Create lists for inputs to fully connected layers
        self.fully_conn_1_input_tensor = []
        self.fully_conn_2_input_tensor = []

        # Create activations lists
        self.TanH_output = np.zeros((batch_size, self.hidden_size))
        self.Sigmoid_output = np.zeros((batch_size, self.output_size))

        # Process each input in the batch (timewise)
        for i in range(batch_size):
            new_input = np.zeros((1, self.input_size + self.hidden_size))
            # Combine input tensor with previous hidden state
            new_input[0, :self.input_size] = input_tensor[i]
            new_input[0, self.input_size:] = self.hidden_state[i]

            # Forward pass through the layers
            self.hidden_state[i + 1] = self.tanH.forward(self.fully_conn_1.forward(new_input))
            self.fully_conn_1_input_tensor.append(self.fully_conn_1.input_tensor)

            output[i] = self.sigmoid.forward(self.fully_conn_2.forward(np.expand_dims(self.hidden_state[i + 1], axis=0)))[0]
            self.fully_conn_2_input_tensor.append(self.fully_conn_2.input_tensor)

            # Store activations for use in backpropagation
            self.TanH_output[i] = self.tanH.activations
            self.Sigmoid_output[i] = self.sigmoid.activations

        # Update the previous hidden state for the next batch
        self.prev_hidden_state = self.hidden_state[-1]

        return output

    def backward(self, error_tensor):
        batch_size = error_tensor.shape[0]
        output_tensor = np.zeros((batch_size, self.input_size))

        # Initialize gradient accumulators
        gradient_weights_fully_conn_2 = np.zeros_like(self.fully_conn_2.weights)
        gradient_weights_fully_conn_1 = np.zeros_like(self.fully_conn_1.weights)

        # Error tensor for hidden state from previous steps
        self.error_tensor_h = np.zeros(self.hidden_size)

        # Iterate over each timestep in reversed order
        for i in reversed(range(batch_size)):
            # Set the input tensors for the current time step
            self.fully_conn_2.input_tensor = self.fully_conn_2_input_tensor[i]
            self.fully_conn_1.input_tensor = self.fully_conn_1_input_tensor[i]

            # Set TanH and Sigmoid activations based on forward pass outputs
            self.tanH.activations = self.TanH_output[i].reshape(1, -1)
            self.sigmoid.activations = self.Sigmoid_output[i].reshape(1, -1)

            # Compute the gradients for FullyConnected 2 using the Sigmoid backward method
            error_tensor_fully_conn_2 = self.fully_conn_2.backward(
                self.sigmoid.backward(np.expand_dims(error_tensor[i], axis=0)))

            # Combine error from FullyConnected 2 and the previous error (hidden state)
            grad_vor_tanh = error_tensor_fully_conn_2 + self.error_tensor_h

            # Compute the gradients for FullyConnected 1 using the TanH backward method
            error_tensor_fully_conn_1 = self.fully_conn_1.backward(self.tanH.backward(grad_vor_tanh))

            # Split the gradients into input and hidden state gradients
            error_tensor_x = error_tensor_fully_conn_1[:, :self.input_size]
            self.error_tensor_h = error_tensor_fully_conn_1[:, self.input_size:]

            # Store the results for output at this time step
            output_tensor[i] = error_tensor_x

            # Accumulate the gradients in the temp vars for later
            gradient_weights_fully_conn_2 += self.fully_conn_2.gradient_weights
            gradient_weights_fully_conn_1 += self.fully_conn_1.gradient_weights

        # After finishing backward pass through all timesteps update properties
        self.fully_conn_2.gradient_weights = gradient_weights_fully_conn_2
        self.fully_conn_1.gradient_weights = gradient_weights_fully_conn_1

        # Apply optimizer if it exists, to adjust the weights
        if self.optimizer is not None:
            self.fully_conn_2.weights = self.optimizer2.calculate_update(self.fully_conn_2.weights,
                                                                         self.fully_conn_2.gradient_weights)
            self.weights = self.optimizer.calculate_update(self.weights, self.fully_conn_1.gradient_weights)

        return output_tensor

    # Regularization loss computation
    def calculate_regularization_loss(self):
        return self.optimizer.regularizer.norm(self.weights)

    # Weight initialization
    def initialize(self, weights_initializer, bias_initializer):
        self.fully_conn_2.initialize(weights_initializer, bias_initializer)
        self.fully_conn_1.initialize(weights_initializer, bias_initializer)
