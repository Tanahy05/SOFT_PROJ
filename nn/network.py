"""
NeuralNetwork: a feedforward network (multi-layer perceptron) built from Layers.

Typical use:
    net = NeuralNetwork(layer_sizes=[3, 8, 1], activations=["tanh", "linear"],
                        learning_rate=0.01, epochs=500, batch_size=32, loss="mse")
    net.train(X_train, y_train)
    print(net.evaluate(X_test, y_test))
    y_pred = net.predict(X_new)
    net.save("model.json")
    net2 = NeuralNetwork.load("model.json")
"""
import json

import numpy as np

from .layer import Layer
from .losses import LOSSES, METRICS


class NeuralNetwork:
    def __init__(self, layer_sizes, activations, learning_rate=0.01, epochs=100,
                 batch_size=32, loss="mse", seed=None):
        """
        layer_sizes : list of neuron counts, including the input size.
                      [3, 8, 1] = 3 inputs, one hidden layer of 8, 1 output.
        activations : one activation name per layer after the input,
                      so len(activations) == len(layer_sizes) - 1.
        learning_rate, epochs, batch_size, loss : training hyperparameters.
        seed        : fix the random numbers so results are repeatable.
        """
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Need exactly one activation per layer (len(layer_sizes) - 1).")
        if loss not in LOSSES:
            raise ValueError(f"Unknown loss '{loss}'. Choose from {list(LOSSES)}")

        # ---- architecture ----
        self.layer_sizes = list(layer_sizes)
        self.activations = list(activations)

        # ---- hyperparameters ----
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.loss_name = loss
        self.loss_fn, self.loss_gradient = LOSSES[loss]
        self.seed = seed

        # ---- build the layers ----
        self.rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(len(activations)):
            self.layers.append(Layer(layer_sizes[i], layer_sizes[i + 1], activations[i], self.rng))

        self.history = []  # training loss after each epoch

    # ------------------------------------------------------------------
    # Forward and backward
    # ------------------------------------------------------------------
    def forward(self, X):
        """Pass the input through every layer in order."""
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, y_true, y_pred):
        """Start from the loss gradient and go through the layers in reverse."""
        grad = self.loss_gradient(y_true, y_pred)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self):
        for layer in self.layers:
            layer.update(self.learning_rate)

    # ------------------------------------------------------------------
    # Training, evaluation, prediction
    # ------------------------------------------------------------------
    def train(self, X, y, verbose=True, print_every=None):
        """
        Mini-batch gradient descent.
        Each epoch: shuffle the data, split it into batches, and for each batch
        do forward -> loss gradient -> backward -> update weights.
        """
        X, y = self._as_2d(X), self._as_2d(y)
        n = X.shape[0]
        if print_every is None:
            print_every = max(1, self.epochs // 10)

        for epoch in range(1, self.epochs + 1):
            order = self.rng.permutation(n)          # shuffle each epoch
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                y_pred = self.forward(X[idx])
                self.backward(y[idx], y_pred)
                self.update()

            epoch_loss = self.loss_fn(y, self.forward(X))
            self.history.append(float(epoch_loss))
            if verbose and (epoch % print_every == 0 or epoch == 1):
                print(f"epoch {epoch:5d}/{self.epochs}  loss = {epoch_loss:.6f}")
        return self.history

    def predict(self, X):
        """Return the network output for new inputs."""
        return self.forward(self._as_2d(X))

    def evaluate(self, X, y):
        """Return a dict of error metrics (MSE, MAE, RMSE) on the given data."""
        y = self._as_2d(y)
        y_pred = self.predict(X)
        return {name: float(fn(y, y_pred)) for name, fn in METRICS.items()}

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------
    def save(self, path):
        """Save architecture, hyperparameters and weights to a JSON file."""
        data = {
            "layer_sizes": self.layer_sizes,
            "activations": self.activations,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "loss": self.loss_name,
            "seed": self.seed,
            "weights": [layer.W.tolist() for layer in self.layers],
            "biases": [layer.b.tolist() for layer in self.layers],
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        """Rebuild a network from a JSON file written by save()."""
        with open(path) as f:
            data = json.load(f)
        net = cls(data["layer_sizes"], data["activations"],
                  learning_rate=data["learning_rate"], epochs=data["epochs"],
                  batch_size=data["batch_size"], loss=data["loss"], seed=data["seed"])
        for layer, W, b in zip(net.layers, data["weights"], data["biases"]):
            layer.W = np.array(W)
            layer.b = np.array(b)
        return net

    # ------------------------------------------------------------------
    def summary(self):
        print("NeuralNetwork")
        print(f"  input size : {self.layer_sizes[0]}")
        for i, layer in enumerate(self.layers, start=1):
            print(f"  layer {i}    : {layer.n_inputs} -> {layer.n_neurons}  ({layer.activation_name})")
        print(f"  loss={self.loss_name}  lr={self.learning_rate}  epochs={self.epochs}  batch={self.batch_size}")

    @staticmethod
    def _as_2d(a):
        """Make sure data is a 2D float array: (n_samples, n_features)."""
        a = np.asarray(a, dtype=float)
        return a.reshape(-1, 1) if a.ndim == 1 else a
