from Layers import *
from Optimization import *
import numpy as np

class NeuralNetwork:
    def __init__(self, optimizer, loss: [], layers: [], data_layer, loss_layer):
        self.optimizer = optimizer
        self.loss = loss
        self.layers = layers
        self.data_layer = data_layer
        self.loss_layer = loss_layer

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        loss = self.loss_layer.forward(input_tensor, label_tensor)
        return loss

    def backward(self):
        label_tensor = self.loss_layer.backward()
        for layer in reversed(self.layers):
            label_tensor = layer.backward(label_tensor)

    def append_layer(self, layer):
        if self.optimizer:
            layer.optimizer = self.optimizer


