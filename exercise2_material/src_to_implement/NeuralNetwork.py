from Layers import *
from Optimization import *
import numpy as np
import copy

class NeuralNetwork:
    def __init__(self, optimizer, weights_initializer=None, bias_initializer=None, loss=None, layers=None, data_layer=None, loss_layer=None):
        if loss is None:
            loss = []
        if layers is None:
            layers = []
        if data_layer is None:
            data_layer = []
        if loss_layer is None:
            loss_layer = []
        self.optimizer = optimizer
        self.weights_initializer = weights_initializer
        self.bias_initializer = bias_initializer
        self.loss = loss
        self.layers = layers
        self.data_layer = data_layer
        self.loss_layer = loss_layer

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        self.label_tensor = label_tensor
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        loss = self.loss_layer.forward(input_tensor, label_tensor)
        return loss

    def backward(self):
        #label_tensor = self.loss_layer.backward()
        #for layer in reversed(self.layers):
        #    label_tensor = layer.backward(label_tensor)

        #input_tensor, label_tensor = self.data_layer.next()
        error_tensor = self.loss_layer.backward(self.label_tensor)
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)

    def append_layer(self, layer):
        if layer.trainable:
            layer.optimizer = copy.deepcopy(self.optimizer)
            if self.weights_initializer and self.bias_initializer:
                layer.initialize(self.weights_initializer, self.bias_initializer)
        self.layers.append(layer)

    def train(self, iterations):
        for i in range(iterations):
            self.loss.append(self.forward())
            self.backward()

    def test(self, input_tensor):
        output = copy.deepcopy(input_tensor)
        for layer in self.layers:
            output = layer.forward(output)

        return output



