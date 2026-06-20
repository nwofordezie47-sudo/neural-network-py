"""
A neural network from scratch — numpy only, no autograd, no frameworks.

Same architecture as the JS version: 2 inputs -> 4 hidden -> 1 output,
sigmoid activations, trained on XOR with plain gradient descent.

The point of this file is to show the vectorized form: every loop over
neurons in the JS version becomes a single matrix multiply here.
"""

import numpy as np

np.random.seed(0)

# Data: XOR. Not linearly separable -> requires a hidden layer to learn.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])          # shape (4, 2)
Y = np.array([[0], [1], [1], [0]])                       # shape (4, 1)

# Architecture
input_size, hidden_size, output_size = 2, 4, 1

W1 = np.random.uniform(-1, 1, (input_size, hidden_size))   # (2, 4)
b1 = np.zeros((1, hidden_size))                             # (1, 4)
W2 = np.random.uniform(-1, 1, (hidden_size, output_size))   # (4, 1)
b2 = np.zeros((1, output_size))                              # (1, 1)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def dsigmoid(a):
    # derivative of sigmoid, expressed in terms of its OWN output (a),
    # which is why we save activations during the forward pass.
    return a * (1 - a)


def forward(x):
    z1 = x @ W1 + b1          # (n, 2) @ (2, 4) -> (n, 4)
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2         # (n, 4) @ (4, 1) -> (n, 1)
    a2 = sigmoid(z2)
    return a1, a2


def train_epoch(lr):
    global W1, b1, W2, b2

    # ---- forward pass (all 4 examples at once) ----
    a1, a2 = forward(X)

    # ---- loss: mean squared error ----
    error = Y - a2                      # (4, 1)
    loss = np.mean(error ** 2)

    # ---- backward pass ----
    d_output = error * dsigmoid(a2)                     # (4, 1)
    d_hidden = (d_output @ W2.T) * dsigmoid(a1)          # (4, 4)

    # ---- gradients (averaged over the batch via the transpose-matmul) ----
    grad_W2 = a1.T @ d_output                            # (4, 1)
    grad_b2 = np.sum(d_output, axis=0, keepdims=True)
    grad_W1 = X.T @ d_hidden                              # (2, 4)
    grad_b1 = np.sum(d_hidden, axis=0, keepdims=True)

    # ---- gradient descent step ----
    W2 += lr * grad_W2
    b2 += lr * grad_b2
    W1 += lr * grad_W1
    b1 += lr * grad_b1

    return loss


if __name__ == "__main__":
    lr = 3.0
    epochs = 5000

    for epoch in range(1, epochs + 1):
        loss = train_epoch(lr)
        if epoch % 500 == 0:
            print(f"epoch {epoch:5d}  loss {loss:.6f}")

    print("\nFinal predictions:")
    _, predictions = forward(X)
    for x, y, pred in zip(X, Y, predictions):
        print(f"  input {x}  target {y[0]}  predicted {pred[0]:.4f}")