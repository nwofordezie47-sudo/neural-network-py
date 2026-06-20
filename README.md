# Neural Network – XOR Demo (Python)

## Overview
A minimal neural network implemented from scratch using **only NumPy**. It demonstrates a 2‑input → 4‑hidden → 1‑output architecture that learns the XOR problem via plain gradient descent.

## Quick‑Start
```bash
# 1. Verify Python 3 is installed
python3 --version
# Example output: Python 3.12.0

# 2. Install NumPy (use a virtual environment if you prefer)
pip install numpy --break-system-packages
```

```bash
# 3. Run the script (self‑contained, no extra setup needed)
python3 neural-net.py
```
The script trains for **5000 epochs**, prints the loss every 500 epochs, and finally shows the four XOR predictions.

## Tweaking Hyper‑parameters
Edit the values near the bottom of the file (inside the `if __name__ == "__main__":` block):
```python
lr = 3.0          # learning rate – try 0.5 (slow, stable) or 10 (fast, may be unstable)
epochs = 5000    # total training steps – try 500 to see under‑training
```

## Importing Functions in Your Own Code
All core functions are plain Python functions, so you can import them into another script or a Jupyter notebook:
```python
from neural_net import forward, train_epoch, X, Y

# Train for a custom number of steps
for _ in range(2000):
    train_epoch(lr=3.0)

_, predictions = forward(X)
print(predictions)
```
This makes it easy to log loss values, plot them with Matplotlib, or integrate the network into a larger project.

## Using Your Own Data
The network only cares that:
- `X` is shaped `(n_samples, 2)` – two input features per example.
- `Y` is shaped `(n_samples, 1)` – a single target per example.
Replace the arrays at the top of the file with your own data and the rest of the code works unchanged.
```python
# Example: a simple 2‑D classification problem
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.5]])
Y = np.array([[0], [1], [1], [0], [1]])
```

## Architecture Note
The current implementation hard‑codes the layer sizes:
```python
input_size, hidden_size, output_size = 2, 4, 1
```
If you need a different architecture (more layers, different widths), you would have to edit the matrix shapes manually. A future refactor could wrap the logic in a small reusable `NeuralNet` class to make this configurable without touching internal code.


