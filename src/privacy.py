from __future__ import annotations
import time
import numpy as np

class PaillierHE:
    """Additive-homomorphic helper for integer vectors using python-phe."""
    def __init__(self, key_length=1024):
        from phe import paillier
        self.public_key, self.private_key = paillier.generate_paillier_keypair(n_length=key_length)

    def encrypt(self, values):
        t = time.perf_counter()
        enc = [self.public_key.encrypt(int(v)) for v in np.asarray(values).tolist()]
        return enc, time.perf_counter() - t

    def weighted_sum(self, encrypted_vectors, integer_weights):
        if not encrypted_vectors:
            raise ValueError("No encrypted vectors")
        t = time.perf_counter()
        m = len(encrypted_vectors[0])
        total = []
        for j in range(m):
            acc = encrypted_vectors[0][j] * int(integer_weights[0])
            for i in range(1, len(encrypted_vectors)):
                acc = acc + encrypted_vectors[i][j] * int(integer_weights[i])
            total.append(acc)
        return total, time.perf_counter() - t

    def decrypt(self, encrypted_values):
        t = time.perf_counter()
        vals = np.asarray([self.private_key.decrypt(v) for v in encrypted_values], dtype=np.float64)
        return vals, time.perf_counter() - t

def make_private_with_opacus(model, optimizer, loader, noise_multiplier, max_grad_norm):
    from opacus import PrivacyEngine
    pe = PrivacyEngine()
    model, optimizer, loader = pe.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=float(noise_multiplier),
        max_grad_norm=float(max_grad_norm),
    )
    return model, optimizer, loader, pe
