"""Quantum-Inspired Methods: compress a picture with the singular value decomposition.

Run: python compress_image.py [your_photo.jpg]. Without a file it uses a sample photograph that ships with scikit-learn.
"""
import sys

import numpy as np
from PIL import Image

if len(sys.argv) > 1:
    picture = Image.open(sys.argv[1])
else:
    from sklearn.datasets import load_sample_image
    picture = Image.fromarray(load_sample_image("china.jpg"))
grey = np.asarray(picture.convert("L"), dtype=float)
rows, cols = grey.shape
U, s, V = np.linalg.svd(grey, full_matrices=False)
print(f"{rows} x {cols} pixels, {rows * cols:,} numbers")
for keep in (5, 20, 80):
    small = (U[:, :keep] * s[:keep]) @ V[:keep]
    numbers = keep * (rows + cols + 1)
    error = np.linalg.norm(grey - small) / np.linalg.norm(grey)
    print(f"keep {keep:3d} values: {numbers:,} numbers ({numbers / grey.size:.0%}), relative error {error:.3f}")
    Image.fromarray(np.clip(small, 0, 255).astype("uint8")).save(f"compressed_{keep}.png")
