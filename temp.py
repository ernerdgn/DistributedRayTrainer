print("Step 1: Python starts...")

import os
print("Step 2: Imported os")

import numpy
print("Step 3: Imported numpy")

import torch
print("Step 4: Imported torch")

print(f"Torch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")