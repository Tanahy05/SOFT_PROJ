"""
Loss functions and their gradients.

Each loss has two functions:
    loss(y_true, y_pred)      -> one number (how wrong the predictions are)
    gradient(y_true, y_pred)  -> dLoss/dy_pred, same shape as y_pred
                                 (this is where backpropagation starts)
"""
import numpy as np


def mse(y_true, y_pred):
    """Mean Squared Error: average of (prediction - target)^2."""
    return np.mean((y_pred - y_true) ** 2)


def mse_gradient(y_true, y_pred):
    """Derivative of MSE with respect to each prediction: 2 * (y_pred - y_true) / N."""
    return 2.0 * (y_pred - y_true) / y_true.size


# name -> (loss function, gradient function)
LOSSES = {
    "mse": (mse, mse_gradient),
}


# ---- Evaluation metrics (only used to report results, not for training) ----

def mae(y_true, y_pred):
    """Mean Absolute Error: average of |prediction - target|."""
    return np.mean(np.abs(y_pred - y_true))


def rmse(y_true, y_pred):
    """Root Mean Squared Error: sqrt(MSE), in the same units as the target."""
    return np.sqrt(mse(y_true, y_pred))


METRICS = {
    "mse": mse,
    "mae": mae,
    "rmse": rmse,
}
