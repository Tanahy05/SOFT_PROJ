"""
Demo and self-test for the from-scratch neural network.
Run from the soft_computing_project folder:   python demo_nn.py

1. Gradient check  : backprop gradients match numerical (finite-difference) gradients
2. XOR             : a classic problem a single neuron cannot solve
3. Noisy sine      : a small regression problem, evaluated with MSE / MAE / RMSE
4. Save and load   : the loaded model gives exactly the same predictions
"""
import os
import tempfile

import numpy as np

from nn import NeuralNetwork


def gradient_check():
    print("=== 1. Gradient check ===")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 3))
    y = rng.normal(size=(5, 2))
    net = NeuralNetwork([3, 4, 4, 2], ["tanh", "sigmoid", "linear"], seed=1)

    # Analytical gradients from backpropagation
    net.backward(y, net.forward(X))

    eps = 1e-6
    worst = 0.0
    for layer in net.layers:
        for param, grad in ((layer.W, layer.dW), (layer.b, layer.db)):
            for i in np.ndindex(param.shape):
                old = param[i]
                param[i] = old + eps
                loss_plus = net.loss_fn(y, net.forward(X))
                param[i] = old - eps
                loss_minus = net.loss_fn(y, net.forward(X))
                param[i] = old
                numerical = (loss_plus - loss_minus) / (2 * eps)
                rel_error = abs(numerical - grad[i]) / max(1e-8, abs(numerical) + abs(grad[i]))
                worst = max(worst, rel_error)
    print(f"largest relative error = {worst:.2e}  ->", "PASS" if worst < 1e-5 else "FAIL")
    return worst < 1e-5


def xor_demo():
    print("\n=== 2. XOR ===")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    net = NeuralNetwork([2, 4, 1], ["tanh", "sigmoid"],
                        learning_rate=0.5, epochs=3000, batch_size=4, seed=42)
    net.summary()
    net.train(X, y, print_every=1000)
    pred = net.predict(X)
    for xi, p in zip(X, pred):
        print(f"  {xi.astype(int)} -> {p[0]:.3f}")
    ok = np.all((pred > 0.5) == (y > 0.5))
    print("XOR solved ->", "PASS" if ok else "FAIL")
    return ok


def sine_demo():
    print("\n=== 3. Noisy sine regression ===")
    rng = np.random.default_rng(0)
    X = rng.uniform(-np.pi, np.pi, size=(400, 1))
    y = np.sin(X) + rng.normal(0, 0.1, size=X.shape)

    # train / test split (80 / 20)
    X_train, X_test = X[:320], X[320:]
    y_train, y_test = y[:320], y[320:]

    net = NeuralNetwork([1, 16, 16, 1], ["tanh", "tanh", "linear"],
                        learning_rate=0.05, epochs=500, batch_size=16, seed=7)
    net.summary()
    net.train(X_train, y_train, print_every=100)
    metrics = net.evaluate(X_test, y_test)
    print("test metrics:", {k: round(v, 4) for k, v in metrics.items()})
    ok = metrics["rmse"] < 0.2   # noise std is 0.1, so this means it learned the curve
    print("Sine fitted ->", "PASS" if ok else "FAIL")
    return net, X_test, ok


def save_load_demo(net, X_test):
    print("\n=== 4. Save and load ===")
    path = os.path.join(tempfile.gettempdir(), "sine_model.json")
    net.save(path)
    loaded = NeuralNetwork.load(path)
    same = np.allclose(net.predict(X_test), loaded.predict(X_test))
    print(f"saved to {path}")
    print("predictions identical after load ->", "PASS" if same else "FAIL")
    return same


if __name__ == "__main__":
    results = [gradient_check(), xor_demo()]
    net, X_test, ok = sine_demo()
    results += [ok, save_load_demo(net, X_test)]
    print("\nALL TESTS PASSED" if all(results) else "\nSOME TESTS FAILED")
