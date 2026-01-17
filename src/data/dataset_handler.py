import torch
from torch.utils.data import DataLoader, TensorDataset
from src.core.interfaces import IDatasetHandler

class SyntheticDatasetHandler(IDatasetHandler):
    """
    Generates synthetic data (random numbers) to simulate a training task.
    Perfect for testing infrastructure without downloading large files.
    """
    def __init__(self, data_size: int = 10000, batch_size: int = 32):
        self.data_size = data_size
        self.batch_size = batch_size
        self.data = None
        self.targets = None

    def load_data(self) -> None:
        print(f"Generating {self.data_size} synthetic samples...")
        # Create random input vectors (size 10) and random target integers (0 or 1)
        self.data = torch.randn(self.data_size, 10)
        self.targets = torch.randint(0, 2, (self.data_size,))

    def get_shard(self, worker_id: int, total_workers: int) -> DataLoader:
        if self.data is None:
            self.load_data()
            
        # 1. Calculate the slice for this specific worker
        # If we have 1000 items and 2 workers:
        # Worker 0 gets 0-500
        # Worker 1 gets 500-1000
        items_per_worker = self.data_size // total_workers
        start_idx = worker_id * items_per_worker
        end_idx = start_idx + items_per_worker

        # 2. Slice the tensors
        shard_data = self.data[start_idx:end_idx]
        shard_targets = self.targets[start_idx:end_idx]

        # 3. Return a DataLoader (standard PyTorch iterator)
        dataset = TensorDataset(shard_data, shard_targets)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)