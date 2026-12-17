"""
Activation functions and their derivatives.

Each activation has two functions:
    forward(z)     -> the activation output a = f(z)
    derivative(z)  -> f'(z), used during backpropagation

To add a new activation, write the two functions and add them to ACTIVATIONS.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z):
    return np.tanh(z)


def tanh_derivative(z):
    return 1.0 - np.tanh(z) ** 2


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def linear(z):
    return z


def linear_derivative(z):
    return np.ones_like(z)


# name -> (function, derivative)
ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
    "linear": (linear, linear_derivative),
}
