import ray
import torch
import time
from tqdm import tqdm
from src.core.interfaces import IModelArchitecture, IDatasetHandler
from src.models.simple_net import SimpleModelArchitecture
from src.data.dataset_handler import SyntheticDatasetHandler
from src.nodes.parameter_server import ParameterServer
from src.nodes.worker_node import RayWorker

def run_distributed_training(num_workers=2, epochs=5, steps_per_epoch=50):
    # 1. Initialize Ray (The "Operating System" for the cluster)
    # If you were on a real cluster, you would point this to the head node IP.
    ray.init(ignore_reinit_error=True)
    print(f"Cluster Initialized: {ray.cluster_resources()}")

    # 2. Setup Shared Resources
    arch = SimpleModelArchitecture()
    dataset = SyntheticDatasetHandler(data_size=5000)

    # 3. Spawn the Parameter Server (The Brain)
    # This runs on its own process
    server = ParameterServer.remote(arch)

    # 4. Spawn the Workers (The Muscles)
    # These run on separate processes (or separate machines in real life)
    print(f"Spawning {num_workers} worker actors...")
    workers = [
        RayWorker.remote(worker_id, num_workers, arch, dataset) 
        for worker_id in range(num_workers)
    ]

    # 5. The Distributed Training Loop
    print("Starting Distributed Training...")
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        start_time = time.time()
        
        # We use tqdm manually since we aren't inside a standard loop
        with tqdm(total=steps_per_epoch, desc=f"Epoch {epoch+1}") as pbar:
            for _ in range(steps_per_epoch):
                
                # A. Synchronization: Get latest global weights
                # 'current_weights' is a Ray ObjectRef (a pointer to data), not the data itself yet.
                current_weights_ref = server.get_weights.remote()

                # B. Scatter: Send weights to all workers & trigger computation
                # This happens in parallel! Ray handles the serialization.
                gradient_futures = [
                    worker.compute_gradients.remote(current_weights_ref) 
                    for worker in workers
                ]

                # C. Gather: Wait for all workers to finish their batch
                # ray.get() is the blocking call. It waits until all workers return.
                results = ray.get(gradient_futures)
                
                # Separate gradients and loss values
                # results is a list of tuples: [(grads, loss), (grads, loss)...]
                gradients = [r[0] for r in results]
                losses = [r[1] for r in results]

                # D. Update: Send gradients back to Server to update global model
                server.apply_gradients.remote(gradients)
                
                # Tracking
                step_loss = sum(losses) / len(losses)
                epoch_loss += step_loss
                pbar.set_postfix(loss=step_loss)
                pbar.update(1)

        avg_epoch_loss = epoch_loss / steps_per_epoch
        duration = time.time() - start_time
        print(f"Epoch {epoch+1} Done. Avg Loss: {avg_epoch_loss:.4f}. Time: {duration:.2f}s")

    # Shutdown Ray
    ray.shutdown()

if __name__ == "__main__":
    # You can increase num_workers to 4 or 8 to see how your CPU handles it!
    run_distributed_training(num_workers=2, epochs=5)