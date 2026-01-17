import ray
import torch
import numpy as np
from src.core.interfaces import IModelArchitecture

@ray.remote
class ParameterServer:
    """
    The central coordinator. It holds the 'True' model weights.
    """
    def __init__(self, arch: IModelArchitecture):
        # Initialize the Master Model
        self.model = arch.get_model()
        self.optimizer = arch.get_optimizer(self.model)
        
    def get_weights(self):
        """Returns the current state of the global model."""
        return {k: v.cpu() for k, v in self.model.named_parameters()}

    def apply_gradients(self, gradients_list):
        """
        Receives a list of gradients (one from each worker),
        averages them, and updates the global model.
        """
        # 1. Zero out current gradients
        self.optimizer.zero_grad()
        
        # 2. Average the gradients from all workers
        # (This is the mathematical core of Distributed Data Parallelism)
        avg_grads = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                # Stack gradients from all workers and take mean
                grads = [g[name] for g in gradients_list]
                avg_grads[name] = torch.stack(grads).mean(dim=0)

        # 3. Apply averaged gradients to the Master Model
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name in avg_grads:
                    p.grad = avg_grads[name]

        # 4. Step the optimizer
        self.optimizer.step()
        
        return self.get_weights()