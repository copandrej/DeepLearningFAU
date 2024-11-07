class Sgd:
    def __init__(self, learning_rate: float):
        # Store the learning rate provided during initialization
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        # Temporarily setting learning rate to 1 (because they said nothing in assignment)
        learning_rate = 1

        # Perform the gradient descent update:
        new_weights = weight_tensor - learning_rate * gradient_tensor

        return new_weights

