import numpy as np


class CrossEntropyLoss:
    def __init__(self):
        pass

    def forward(self, prediction_tensor, label_tensor):
        """
        Computes the Loss value according to the CrossEntropy Loss formula accumulated over the batch
        """
        epsilon = 1e-10  # Small value to avoid log(0)
        #self.prediction_tensor = np.clip(prediction_tensor, epsilon, 1. - epsilon)
        eps = np.finfo(prediction_tensor.dtype).eps
        self.prediction_tensor = prediction_tensor + eps

        loss = -np.sum(label_tensor * np.log(self.prediction_tensor))
        return loss

    def backward(self, label_tensor):
        """
        Computes the gradient of the loss with respect to the prediction tensor
        """
        return -(label_tensor / self.prediction_tensor)



