class BaseLayer:
    def __init__(self):
        self.trainable = False
        self.default_parameters = []
        self.input_tensor = None
        self.testing_phase = False
