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
        self.regularization_loss = 0

    def compute_regularization_loss(self):
        reg_loss = 0
        for layer in self.layers:
            if hasattr(layer, 'weights') and hasattr(layer, 'optimizer') and layer.optimizer.regularizer:
                reg_loss += layer.optimizer.regularizer.norm(layer.weights)
        return reg_loss

    @property
    def phase(self):
        return self.testing_phase

    @phase.setter
    def phase(self, testing_phase):
        self.testing_phase = testing_phase
        for layer in self.layers:
            layer.testing_phase = testing_phase

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        self.label_tensor = label_tensor
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)

        self.regularization_loss = self.compute_regularization_loss()
        loss = self.loss_layer.forward(input_tensor, label_tensor)+self.regularization_loss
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
        self.phase = False  # Training-Phase
        for i in range(iterations):
            self.loss.append(self.forward())
            self.backward()

    def test(self, input_tensor):
        self.phase = True
        output = copy.deepcopy(input_tensor)
        for layer in self.layers:
            output = layer.forward(output)

        return output



