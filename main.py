import torch
import torch.nn as nn
from src.core.interfaces import IModelArchitecture, IDatasetHandler
from src.models.simple_net import SimpleModelArchitecture
from src.data.dataset_handler import SyntheticDatasetHandler
from tqdm import tqdm

class LocalTrainer:
    """
    A standard, single-thread trainer to prove our math works 
    before we distribute it with Ray.
    """
    def __init__(self, 
                 arch: IModelArchitecture, 
                 data_handler: IDatasetHandler,
                 epochs: int = 5):
        self.arch = arch
        self.data_handler = data_handler
        self.epochs = epochs
        
        # Initialize the components
        self.model = self.arch.get_model()
        self.optimizer = self.arch.get_optimizer(self.model)
        self.criterion = self.arch.get_loss_function()

    def train(self):
        print(f"Starting Local Training for {self.epochs} epochs...")
        
        # Get data (simulating that we are Worker #0 out of 1 total workers)
        train_loader = self.data_handler.get_shard(worker_id=0, total_workers=1)

        for epoch in range(self.epochs):
            total_loss = 0.0
            
            # Progress bar for visual feedback
            with tqdm(train_loader, unit="batch") as tepoch:
                for inputs, targets in tepoch:
                    tepoch.set_description(f"Epoch {epoch+1}")
                    
                    # 1. Zero Gradients
                    self.optimizer.zero_grad()
                    
                    # 2. Forward Pass
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    
                    # 3. Backward Pass
                    loss.backward()
                    
                    # 4. Update Weights
                    self.optimizer.step()
                    
                    total_loss += loss.item()
                    tepoch.set_postfix(loss=loss.item())
            
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1} Complete. Average Loss: {avg_loss:.4f}")

if __name__ == "__main__":
    # Dependency Injection
    architecture = SimpleModelArchitecture()
    dataset = SyntheticDatasetHandler(data_size=5000)
    
    # Run Training
    trainer = LocalTrainer(architecture, dataset)
    trainer.train()