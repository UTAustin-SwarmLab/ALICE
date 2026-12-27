"""Run from the repository root after installing the package."""
import numpy as np
from alice import ALICE

model = ALICE.from_pretrained()
x = np.random.default_rng(0).normal(size=(500, 20)).astype(np.float32)
result = model.predict(x)
print("Threshold:", result.threshold)
print("Directed scores:\n", result.scores)
print("Decoded adjacency:\n", result.adjacency)
