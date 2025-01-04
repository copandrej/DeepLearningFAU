import numpy as np

def calculate_update(weight_tensor, gradient_tensor):
    # Perform the gradient descent update:
    new_weights = weight_tensor - 1 * gradient_tensor

    return new_weights

class Optimizer:
    def __init__(self):
        self.regularizer = None

    def add_regularizer(self, regularizer):
        self.regularizer = regularizer

class Sgd(Optimizer):
    def __init__(self, learning_rate):
        super().__init__()
        # Store the learning rate provided during initialization
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)

        # Perform the gradient descent update:
        new_weights = weight_tensor - self.learning_rate * gradient_tensor

        return new_weights

class SgdWithMomentum(Optimizer):
    def __init__(self, learning_rate, momentum_rate):
        super().__init__()
        # Store the learning rate provided during initialization
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.momentum = None

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)
        # Initialize momentum if it hasn't been set yet
        if self.momentum is None:
            self.momentum = np.zeros_like(weight_tensor, float)

        # Perform the gradient descent and momentum update:
        new_momentum = self.momentum_rate*self.momentum + self.learning_rate*gradient_tensor
        new_weights = weight_tensor - new_momentum

        self.momentum = new_momentum
        '''
        Momentum-Update: v(t+1) = γ  v(t) + η  ∇f(θ(t))
        Gewichts-Update: θ(t+1) = θ(t) - v(t+1)
        '''
        return new_weights

class Adam(Optimizer):
    def __init__(self, learning_rate, mu, rho):
        super().__init__()
        # Store the learning rate provided during initialization
        self.learning_rate = learning_rate
        self.mu = mu
        self.rho = rho
        self.momentum = None
        self.variance = None
        self.iteration = 0

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)
        # Perform the gradient descent update:
        eps=1e-8
        self.iteration += 1

        if self.momentum is None:
            self.momentum = np.zeros_like(weight_tensor, float)

        if self.variance is None:
            self.variance = np.zeros_like(weight_tensor, float)

        new_momentum = self.mu*self.momentum + (1-self.mu) * gradient_tensor
        new_variance = self.rho*self.variance + (1-self.rho) * (gradient_tensor**2)
        momentum_hat = new_momentum/(1-self.mu**self.iteration)
        variance_hat = new_variance/(1-self.rho**self.iteration)
        new_weights = weight_tensor - self.learning_rate*momentum_hat/(np.sqrt(variance_hat)+ eps)

        # Update internal state
        self.momentum = new_momentum
        self.variance = new_variance

        '''
        Momentum-Schätzung (First Moment):
        m(t+1) = β1 * m(t) + (1 - β1) * ∇f(θ(t))
        Varianz-Schätzung (Second Moment):
        v(t+1) = β2 * v(t) + (1 - β2) * [∇f(θ(t))]²
        Bias-Korrektur für First Moment:
        m̂(t+1) = m(t+1) / (1 - β1^(t+1))
        Bias-Korrektur für Second Moment:
        v̂(t+1) = v(t+1) / (1 - β2^(t+1))
        Parameter-Update:
        θ(t+1) = θ(t) - η * m̂(t+1) / (√v̂(t+1) + ε)
        '''
        return new_weights