class Sgd:
    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        learning_rate = 1
        new_weights = weight_tensor - learning_rate * gradient_tensor
        return new_weights

