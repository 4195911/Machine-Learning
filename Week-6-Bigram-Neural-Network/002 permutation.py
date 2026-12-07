import numpy as np

x = np.array([[0, 1, 0],
              [1, 0, 0],
              [0, 0, 1]])

w = np.array([[2, 5, 1],
              [4, 0, 3],
              [7, 6, 8]])

indices = np.argmax(x, axis=1)
print(np.allclose(w[indices], x @ w))