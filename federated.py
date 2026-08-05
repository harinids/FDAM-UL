"""
federated.py
------------
Federated Learning Layer: SOC1..SOCn -> Local Training (FedProx) -> Global
Model Aggregation, matching the architecture diagram.

FedProx (Li et al., 2020) modifies the *local* objective of plain FedAvg by
adding a proximal term mu * ||w - w_global||^2 that discourages local models
from drifting too far from the current global model. This matters here
because the Dirichlet non-IID split makes vanilla FedAvg unstable.
"""
import numpy as np
from model import MLPClassifier
from unlearn import clip_by_norm


class SOCClient:
    def __init__(self, client_id, X, y):
        self.id = client_id
        self.X = X
        self.y = y

    def n_samples(self):
        return len(self.y)

    def local_train_fedprox(self, global_params, model_shape, lr=0.05, epochs=3,
                             batch_size=64, mu=0.01, seed=0):
        """One round of local FedProx training. Returns updated flat params."""
        rng = np.random.default_rng(seed + self.id)
        local_model = MLPClassifier(*model_shape, seed=self.id)
        local_model.set_flat_params(global_params.copy())
        n = self.X.shape[0]
        if n == 0:
            return global_params.copy()

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                bidx = perm[start:start + batch_size]
                Xb, yb = self.X[bidx], self.y[bidx]
                grad = clip_by_norm(local_model.backward(Xb, yb), max_norm=5.0)
                # FedProx proximal term gradient: mu * (w - w_global)
                w = local_model.get_flat_params()
                prox_grad = mu * (w - global_params)
                new_w = w - lr * (grad + prox_grad)
                local_model.set_flat_params(new_w)
        return local_model.get_flat_params()


class FederatedServer:
    def __init__(self, model_shape, seed=0):
        self.model_shape = model_shape  # (n_in, h1, h2, n_out)
        self.global_model = MLPClassifier(*model_shape, seed=seed)

    def aggregate(self, client_updates, client_weights):
        """Weighted average of client parameter vectors (sample-size weighted)."""
        total = sum(client_weights)
        agg = np.zeros_like(client_updates[0])
        for w_params, wt in zip(client_updates, client_weights):
            agg += w_params * (wt / total)
        self.global_model.set_flat_params(agg)
        return agg

    def run_round(self, clients, active_client_ids=None, lr=0.05, epochs=3, mu=0.01, seed=0):
        """
        Runs one federated round. `active_client_ids=None` means all clients
        participate; pass a subset to simulate FULL client-unlearning removal
        (i.e. simply exclude a compromised/drift-affected SOC from future rounds).
        """
        global_params = self.global_model.get_flat_params()
        active = [c for c in clients if active_client_ids is None or c.id in active_client_ids]
        updates, weights = [], []
        for client in active:
            new_params = client.local_train_fedprox(
                global_params, self.model_shape, lr=lr, epochs=epochs, mu=mu, seed=seed)
            updates.append(new_params)
            weights.append(client.n_samples())
        self.aggregate(updates, weights)
        return self.global_model
