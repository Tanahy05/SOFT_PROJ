# Part 1: Neural network from scratch

NumPy is used only for arrays and math. No NN library (no PyTorch, TensorFlow, Keras, scikit-learn models).

## Files

| File | What it contains |
|---|---|
| `nn/activations.py` | sigmoid, tanh, relu, linear and their derivatives |
| `nn/losses.py` | MSE loss and its gradient (for training), plus MSE / MAE / RMSE metrics (for evaluation) |
| `nn/layer.py` | `Layer`: one fully connected layer (weights, biases, forward, backward, update) |
| `nn/network.py` | `NeuralNetwork`: stacks layers, trains, evaluates, predicts, saves and loads |
| `demo_nn.py` | Self-test: gradient check, XOR, noisy sine, save/load |

Run the demo from the `soft_computing_project` folder:

```
python demo_nn.py
```

It should end with `ALL TESTS PASSED` in about a second.

## How to use it

```python
from nn import NeuralNetwork

net = NeuralNetwork(
    layer_sizes=[3, 8, 1],          # 3 inputs, hidden layer of 8 neurons, 1 output
    activations=["tanh", "linear"], # one per layer after the input
    learning_rate=0.01, epochs=500, batch_size=32, loss="mse", seed=0,
)
net.summary()
net.train(X_train, y_train)          # X: (n_samples, n_features), y: (n_samples, n_outputs)
print(net.evaluate(X_test, y_test))  # {'mse': ..., 'mae': ..., 'rmse': ...}
y_pred = net.predict(X_new)
net.save("model.json")
net2 = NeuralNetwork.load("model.json")
```

Tip for real data (for example the HVAC temperatures): scale inputs and targets first
(for example subtract the mean and divide by the standard deviation, using training data only),
and use a `linear` output layer for regression.

## The classes, in plain words

### `Layer`
A layer holds a weight matrix `W` of shape (inputs, neurons) and a bias row `b` of shape (1, neurons).
Weights start as small random numbers (He initialisation for relu, Xavier for the others) so the
signal does not blow up or die out as it passes through the layers. Biases start at zero.

- **forward(X)**: computes `Z = X·W + b` (weighted sum for every neuron) and then `A = f(Z)` (the activation).
  It remembers `X` and `Z` because backpropagation needs them.
- **backward(dA)**: receives `dA`, how much the loss changes when this layer's output changes, and uses the chain rule:
  - `dZ = dA * f'(Z)` (element by element)
  - `dW = Xᵀ · dZ` (how much each weight is to blame)
  - `db = sum of dZ over the batch`
  - returns `dX = dZ · Wᵀ`, which becomes `dA` for the previous layer.
- **update(lr)**: gradient descent: `W = W - lr·dW`, `b = b - lr·db`.

### `NeuralNetwork`
- **Defining the architecture**: `layer_sizes` and `activations` in the constructor create the list of `Layer`s.
- **Hyperparameters**: `learning_rate`, `epochs`, `batch_size`, `loss`, `seed` are set in the constructor.
- **forward(X)**: passes the data through each layer in order. The last layer's output is the prediction.
- **backward(y, y_pred)**: starts from the loss gradient `dL/dy_pred` and calls each layer's `backward` in reverse order.
- **train(X, y)**: mini-batch gradient descent. Every epoch it shuffles the samples, cuts them into batches,
  and for each batch does forward, backward, update. It records the loss on the whole training set after each epoch in `history`.
- **evaluate(X, y)**: returns MSE, MAE and RMSE.
- **predict(X)**: forward pass on new data.
- **save(path) / load(path)**: writes the architecture, hyperparameters, weights and biases to a JSON file,
  and rebuilds an identical network from it.

## The math

**Loss (MSE).** `L = mean((y_pred - y)²)`. Its gradient for each prediction is `2·(y_pred - y) / N`,
where N is the number of values in the batch. Because the 1/N is already here, the layers do not divide again.

**Activations and derivatives.**

| Name | f(z) | f'(z) |
|---|---|---|
| sigmoid | 1 / (1 + e^(-z)) | f(z)·(1 - f(z)) |
| tanh | tanh(z) | 1 - tanh(z)² |
| relu | max(0, z) | 1 if z > 0 else 0 |
| linear | z | 1 |

**Why the chain rule works backwards.** The loss depends on the output, the output depends on the last layer's
weights and inputs, those inputs depend on the previous layer, and so on. Multiplying the local derivatives
from the end to the start gives the gradient for every weight in one pass.

**Metrics.** MAE = mean |y_pred - y| (average error in the target's units). RMSE = √MSE (also in the target's units,
but punishes big errors more).

## How we know it is correct (demo_nn.py)

1. **Gradient check**: nudges every single weight by ±1e-6, measures how the loss changes, and compares that to the
   gradient from backpropagation. They agree to about 1e-8 relative error.
2. **XOR**: needs a hidden layer to solve. The network outputs ≈0 for (0,0),(1,1) and ≈1 for (0,1),(1,0).
3. **Noisy sine**: learns y = sin(x) + noise. Test RMSE ≈ 0.11, close to the noise level of 0.1.
4. **Save/load**: the reloaded model gives exactly the same predictions.
