import ray
import torch
from src.core.interfaces import IModelArchitecture, IDatasetHandler

@ray.remote
class RayWorker:
    """
    A distributed worker that computes gradients on a slice of data.
    """
    def __init__(self, 
                 worker_id: int, 
                 total_workers: int, 
                 arch: IModelArchitecture, 
                 data_handler: IDatasetHandler):
        
        self.worker_id = worker_id
        self.arch = arch
        
        # 1. Initialize Local Model
        self.model = self.arch.get_model()
        self.criterion = self.arch.get_loss_function()
        
        # 2. Get ONLY our slice of data
        self.data_loader = data_handler.get_shard(worker_id, total_workers)
        self.data_iter = iter(self.data_loader)  # Create an iterator for stepping

    def compute_gradients(self, global_weights):
        """
        1. Receive global weights from Server.
        2. Run Forward/Backward pass on ONE batch of local data.
        3. Return the calculated gradients.
        """
        # Load the latest global weights
        self.model.load_state_dict(global_weights)
        self.model.zero_grad()

        try:
            # Get next batch
            inputs, targets = next(self.data_iter)
        except StopIteration:
            # Restart iterator if epoch ends
            self.data_iter = iter(self.data_loader)
            inputs, targets = next(self.data_iter)

        # Forward + Backward
        outputs = self.model(inputs)
        loss = self.criterion(outputs, targets)
        loss.backward()

        # Extract gradients to send back
        gradients = {k: v.grad.cpu() for k, v in self.model.named_parameters()}
        
        return gradients, loss.item()