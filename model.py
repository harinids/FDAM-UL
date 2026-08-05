"""
model.py
--------
A small, dependency-free (numpy-only) feed-forward neural network classifier.

Why not sklearn.MLPClassifier or torch?
- This sandbox has no internet access, so torch cannot be installed.
- Federated averaging, FedProx, gradient-ascent unlearning, and EWC all need
  direct access to gradients and flat parameter vectors, which sklearn's
  MLPClassifier does not expose cleanly. A tiny hand-rolled net gives full
  control with zero external dependencies.

Swap-in note: if you later run this on a machine with internet/torch, you can
replace this file with a torch.nn.Module wrapper that exposes the same
interface (forward, backward, get_flat_params, set_flat_params, clone) and
every other module in this project will keep working unchanged.
"""
import numpy as np


def _one_hot(y, num_classes):
    Y = np.zeros((y.shape[0], num_classes))
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def _relu(x):
    return np.maximum(0, x)


def _relu_grad(x):
    return (x > 0).astype(x.dtype)


def _softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


class MLPClassifier:
    """Two-hidden-layer MLP: input -> H1 (relu) -> H2 (relu) -> softmax."""

    def __init__(self, n_in, n_hidden1, n_hidden2, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.n_in, self.h1, self.h2, self.n_out = n_in, n_hidden1, n_hidden2, n_out
        # He-ish init
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden1))
        self.b1 = np.zeros(n_hidden1)
        self.W2 = rng.normal(0, np.sqrt(2.0 / n_hidden1), (n_hidden1, n_hidden2))
        self.b2 = np.zeros(n_hidden2)
        self.W3 = rng.normal(0, np.sqrt(2.0 / n_hidden2), (n_hidden2, n_out))
        self.b3 = np.zeros(n_out)
        self._shapes = [self.W1.shape, self.b1.shape, self.W2.shape,
                         self.b2.shape, self.W3.shape, self.b3.shape]

    # ---------- forward / backward ----------
    def forward(self, X):
        z1 = np.clip(X @ self.W1 + self.b1, -50, 50)
        a1 = _relu(z1)
        z2 = np.clip(a1 @ self.W2 + self.b2, -50, 50)
        a2 = _relu(z2)
        z3 = np.clip(a2 @ self.W3 + self.b3, -50, 50)
        probs = _softmax(z3)
        cache = (X, z1, a1, z2, a2, z3, probs)
        return probs, cache

    def predict_proba(self, X):
        probs, _ = self.forward(X)
        return probs

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def loss(self, X, y, l2=0.0):
        probs, _ = self.forward(X)
        n = X.shape[0]
        Y = _one_hot(y, self.n_out)
        eps = 1e-9
        ce = -np.sum(Y * np.log(probs + eps)) / n
        if l2 > 0:
            ce += l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2))
        return ce

    def per_sample_loss(self, X, y):
        """Used by the MIA verifier: per-example cross-entropy (loss-based attack)."""
        probs, _ = self.forward(X)
        eps = 1e-9
        n = X.shape[0]
        Y = _one_hot(y, self.n_out)
        return -np.sum(Y * np.log(probs + eps), axis=1)

    def backward(self, X, y, l2=0.0):
        """Returns gradients as a flat vector, same ordering as get_flat_params()."""
        n = X.shape[0]
        probs, (X_, z1, a1, z2, a2, z3, probs_) = self.forward(X)
        Y = _one_hot(y, self.n_out)
        dz3 = (probs - Y) / n
        dW3 = a2.T @ dz3 + 2 * l2 * self.W3
        db3 = dz3.sum(axis=0)
        da2 = dz3 @ self.W3.T
        dz2 = da2 * _relu_grad(z2)
        dW2 = a1.T @ dz2 + 2 * l2 * self.W2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * _relu_grad(z1)
        dW1 = X.T @ dz1 + 2 * l2 * self.W1
        db1 = dz1.sum(axis=0)
        return self._flatten([dW1, db1, dW2, db2, dW3, db3])

    # ---------- flat parameter utilities (needed for FedAvg / FedProx / EWC) ----------
    def _flatten(self, arrs):
        return np.concatenate([a.ravel() for a in arrs])

    def get_flat_params(self):
        return self._flatten([self.W1, self.b1, self.W2, self.b2, self.W3, self.b3])

    def set_flat_params(self, flat):
        idx = 0
        arrs = []
        for shape in self._shapes:
            size = int(np.prod(shape))
            arrs.append(flat[idx:idx + size].reshape(shape))
            idx += size
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = arrs

    def clone(self):
        m = MLPClassifier(self.n_in, self.h1, self.h2, self.n_out)
        m.set_flat_params(self.get_flat_params().copy())
        return m

    def num_params(self):
        return self.get_flat_params().shape[0]
