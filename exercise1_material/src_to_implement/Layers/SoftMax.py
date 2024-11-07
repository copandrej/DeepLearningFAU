import numpy as np
from .Base import BaseLayer


class SoftMax(BaseLayer):
    def __init__(self):
        super().__init__()  # calls constructor

    def forward(self, input_tensor):
        # Store Data
        self.input_tensor = input_tensor
        # activation function
        exp_IT = np.exp(input_tensor)
        # calculate sum
        sum_exp_IT = np.sum(exp_IT, axis=0)

        return exp_IT / sum_exp_IT


    def backward(self, error_tensor):
        # Derivative of activation function
        softmax_derivative = self.forward(self.input_tensor)
        n, m = np.shape(softmax_derivative)
        result = np.zeros_like(error_tensor)
        for i in range(n):  # Loop over each example in the batch
            jacobian = np.zeros((m, m))  # Initialize the Jacobian matrix for this example

            for j in range(m):  # Loop over each element of the softmax output
                for k in range(m):  # Loop over each element of the softmax output
                    if j == k:
                        jacobian[j, k] = softmax_derivative[i, j] * (1 - softmax_derivative[i, j])  # Diagonal elements
                    else:
                        jacobian[j, k] = -softmax_derivative[i, j] * softmax_derivative[i, k]  # Off-diagonal elements

            # Compute the gradient for the current example using the Jacobian
            result[i] = np.dot(jacobian, error_tensor[i])

        return result