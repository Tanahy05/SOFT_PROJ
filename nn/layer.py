"""
A fully connected (dense) layer.

Shapes used everywhere (one row = one sample):
    inputs  X : (batch_size, n_inputs)
    weights W : (n_inputs, n_neurons)
    biases  b : (1, n_neurons)
    output  A : (batch_size, n_neurons)
"""
import numpy as np

from .activations import ACTIVATIONS


class Layer:
    def __init__(self, n_inputs, n_neurons, activation="sigmoid", rng=None):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}'. Choose from {list(ACTIVATIONS)}")
        if rng is None:
            rng = np.random.default_rng()

        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.activation_name = activation
        self.activation, self.activation_derivative = ACTIVATIONS[activation]

        # Weight initialisation: small random numbers whose size depends on the
        # number of inputs, so the signal neither explodes nor vanishes.
        #   relu         -> He initialisation      std = sqrt(2 / n_inputs)
        #   other        -> Xavier initialisation  std = sqrt(1 / n_inputs)
        if activation == "relu":
            std = np.sqrt(2.0 / n_inputs)
        else:
            std = np.sqrt(1.0 / n_inputs)
        self.W = rng.normal(0.0, std, size=(n_inputs, n_neurons))
        self.b = np.zeros((1, n_neurons))

        # Values remembered from the forward pass (needed by backward)
        self.X = None   # input to this layer
        self.Z = None   # weighted sum before activation

        # Gradients filled in by backward
        self.dW = None
        self.db = None

    def forward(self, X):
        """Forward propagation: Z = X.W + b, then A = f(Z)."""
        self.X = X
        self.Z = X @ self.W + self.b
        return self.activation(self.Z)

    def backward(self, dA):
        """
        Backpropagation through this layer.

        dA is dLoss/dA (the gradient coming from the layer after this one).
        Chain rule:
            dZ = dA * f'(Z)          (element-wise)
            dW = X^T . dZ
            db = sum of dZ over the batch
            dX = dZ . W^T            (passed back to the previous layer)
        """
        dZ = dA * self.activation_derivative(self.Z)
        self.dW = self.X.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.W.T
        return dX

    def update(self, learning_rate):
        """Gradient descent step: move weights against the gradient."""
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db
