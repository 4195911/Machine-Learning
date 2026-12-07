# Week 6: Bigram Character Model with Backpropagation

The same bigram character model as Week 5, but instead of counting character pairs, this time I trained a neural network using backpropagation and gradient descent.

## Setup

- Data: 32,033 names; 27 symbols (a-z plus start/end marker `.`).
- Split: 80% training, 10% validation, 10% test (by name).
- Training pairs: 182,540.
- Model: one-hot input (27), weights (27 x 27), softmax output (27).
- No bias and no hidden layer.
- Loss: cross-entropy.
- Gradient calculated manually using NumPy.
- Optimizer: momentum (`lr = 0.3`, `beta = 0.9`).
- Weights initialized with small random values (`randn * 0.01`).

## Results

Training loss during momentum optimization (one step = one full-batch update over all 182,540 pairs):

| Step | Loss |
|---|---|
| 0 | 3.2955 |
| 300 | 2.5472 |
| 1000 | 2.4824 |

For comparison:

| Method | Loss |
|---|---|
| Neural network (momentum) | 2.4824 |
| Counting model (Week 5) | 2.454 |

The neural network approaches the counting model's result.

## Experiments

### Learning rate

| Method | Learning rate | Observation |
|---|---|---|
| Plain GD | 1 | Slow but stable |
| Plain GD | 3 | Smooth convergence |
| Plain GD | 10 | Overshooting |
| Momentum (`beta = 0.9`) | 0.3 | Similar curve to plain GD with `lr = 3` |

With `beta = 0.9`, momentum's steady-state update is approximately 10 times the gradient. This explains why a learning rate of 0.3 with momentum behaves like a learning rate of 3 with plain gradient descent.

### Embedding lookup

In `002 permutation.py`, I checked that multiplying a one-hot matrix by a weight matrix gives the same result as directly selecting rows using integer indices.

- `np.argmax(X, axis=1)` extracts the indices.
- `W[indices]` performs the embedding lookup.
- `np.allclose()` checks that both results match.

## What I learned

- A model starting with nearly uniform probabilities has a loss close to `ln(27) = 3.296`.
- The gradient of softmax with cross-entropy simplifies to `p - y`.
- One-hot matrix multiplication is equivalent to an embedding lookup.
- Momentum accumulates gradients and can make updates larger.
- A learning rate that is too high can cause overshooting.
- With only one previous character as context, the model has limited information.
- The counting model provides a useful reference for the neural network.

## Not done yet

- Validation and test loss.
- Numerical gradient check.
- Further experiments with initialization and optimization.

Results are from single runs with one seed.
