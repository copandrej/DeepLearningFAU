import numpy as np
from .Base import BaseLayer

class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        # Check for single value -> form tuple
        if isinstance(stride_shape, int):
            stride_shape = (stride_shape, stride_shape)

        self.stride_shape = stride_shape
        self.pooling_shape = pooling_shape
        self.max_indices = None
        self.input_shape = None

    def forward(self, input_tensor):
        # reshape to 1D (flatten) and return
        shape = np.shape(input_tensor)

        # Überprüfen, ob der Tensor 2D oder 3D ist
        if len(shape) == 3:
            # Wenn 2D, setze c = 1 und m, n auf die Form der Matrix
            c = 1
            batch_size, m, n = shape
        elif len(shape) == 4:
            # Wenn 3D, entpacke die Form normal
            batch_size, c, m, n = shape
        else:
            raise ValueError(f"Das Input-Tensor muss 2D oder 3D sein, aber es hat {len(shape)} Dimensionen. Shape ist: {shape}.")

        output_height = (m - self.pooling_shape[0]) // self.stride_shape[0] + 1
        output_width = (n - self.pooling_shape[1]) // self.stride_shape[1] + 1
        output_tensor = np.zeros((batch_size, c, output_height, output_width))
        max_indices = np.zeros((batch_size, c, output_height, output_width, 2), dtype=int)  # Speichern der maximalen Indices

        for l in range(batch_size):
            for i in range(c):
                for j in range(output_height):
                    for k in range(output_width):
                        # Bestimme das aktuelle Fenster der Eingabematrix
                        start_h = j * self.stride_shape[0]
                        start_w = k * self.stride_shape[1]
                        end_h = start_h + self.pooling_shape[0]
                        end_w = start_w + self.pooling_shape[1]

                        # Wähle den Maximalwert im aktuellen Pooling-Fenster
                        output_tensor[l, i, j, k] = np.max(input_tensor[l,i,start_h:end_h, start_w:end_w])

                        # Speichere die Positionen der maximalen Werte

                        # Finden des flachen Index des maximalen Elements
                        flat_index = np.argmax(input_tensor[l,i,start_h:end_h, start_w:end_w])

                        # Umwandeln des flachen Indexes in (i, j) Koordinaten
                        pool_h, pool_w = np.unravel_index(flat_index, (end_h - start_h, end_w - start_w))

                        max_indices[l, i, j, k, 0] = start_h + pool_h
                        max_indices[l, i, j, k, 1] = start_w + pool_w

        self.max_indices = max_indices
        self.input_shape = input_tensor.shape
        return output_tensor

    def backward(self, error_tensor):
        batch_size, channels, input_height, input_width = self.input_shape

        _, _, output_height, output_width = error_tensor.shape

        grad_input = np.zeros((batch_size, channels, input_height, input_width))

        for l in range(batch_size):
            for i in range(channels):
                for j in range(output_height):
                    for k in range(output_width):
                        max_h = self.max_indices[l, i, j, k, 0]
                        max_w = self.max_indices[l, i, j, k, 1]

                        # give error to max elements
                        grad_input[l, i, max_h, max_w] += error_tensor[l, i, j, k]

        return grad_input