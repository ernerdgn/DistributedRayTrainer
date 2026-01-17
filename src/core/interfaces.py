import abc
import torch
from typing import Any, Tuple, Dict, Protocol

class IModelArchitecture(abc.ABC):
    """
    The contract that any Neural Network must fulfill to be trained by our system.
    This allows us to swap models without breaking the distributed trainer.
    """
    
    @abc.abstractmethod
    def get_model(self) -> torch.nn.Module:
        """Returns the raw PyTorch model instance."""
        pass

    @abc.abstractmethod
    def get_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Returns the optimizer configured for the given model."""
        pass

    @abc.abstractmethod
    def get_loss_function(self) -> torch.nn.modules.loss._Loss:
        """Returns the loss function to be used."""
        pass

class IDatasetHandler(abc.ABC):
    """
    The contract for data loading. 
    Crucial for distributed training: We must be able to 'shard' (split) data.
    """

    @abc.abstractmethod
    def load_data(self) -> None:
        """Loads data into memory or prepares file paths."""
        pass

    @abc.abstractmethod
    def get_shard(self, worker_id: int, total_workers: int) -> torch.utils.data.Dataset:
        """
        Returns ONLY the slice of data this specific worker should see.
        Math: Data indices = [worker_id * batch_size : (worker_id + 1) * batch_size]
        """
        pass

class ITrainableNode(Protocol):
    """
    Protocol defining what a 'Worker' looks like to the orchestrator.
    This effectively acts as an Interface for our Ray Actors.
    """
    def compute_gradients(self, weights: Dict[str, Any]) -> Dict[str, Any]:
        ...
        
    def get_metrics(self) -> Dict[str, float]:
        ...