def calculate_update(weight_tensor, gradient_tensor):
    # Perform the gradient descent update:
    new_weights = weight_tensor - 1 * gradient_tensor

    return new_weights


class Sgd:
    def __init__(self, learning_rate: float):
        # Store the learning rate provided during initialization
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        # Perform the gradient descent update:
        new_weights = weight_tensor - self.learning_rate * gradient_tensor

        return new_weights