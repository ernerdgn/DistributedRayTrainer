# Distributed PyTorch Training Engine with Ray

A scalable, distributed deep learning training system built from scratch using Python, PyTorch, and Ray.

This project implements the Parameter Server design pattern to parallelize Model Training across multiple nodes (CPUs/GPUs). It demonstrates Data Parallelism by manually handling gradient synchronization, weight distribution, and process orchestration, rather than relying on black-box abstractions.

## Key Features

* Implements a custom Master-Worker (Parameter Server) pattern.
* Designed to scale from a local laptop to a multi-node cluster without code changes.
* Built with solid software engineering principles (Interfaces, Dependency Injection, Strict Typing) to ensure maintainability.
* Integrated with Ray Dashboard for real-time monitoring of memory, CPU, and network overhead.
* Implements Synchronous SGD (Stochastic Gradient Descent) with manual gradient averaging (All-Reduce logic).

## Tech

* **Orchestration:** [Ray](https://www.ray.io/)
* **ML Framework:** PyTorch
* **Language:** Python 3.10+
* **Data Handling:** Custom Sharding Logic for distributed datasets

## Architecture

```text
src/
├── core/           # Interfaces (Contracts)
│   └── interfaces.py
├── nodes/          # Distributed Actors
│   ├── parameter_server.py  # Aggregates Gradients
│   └── worker_node.py       # Computes Gradients on Shards
├── models/         # Neural Network Definitions
├── data/           # Data Loading & Sharding Logic
└── main_distributed.py # Entry Point
```

## The Parameter Server Pattern

1. Initialization: The ParameterServer actor holds the "Source of Truth" model weights.
2. Scatter: The Server broadcasts the current weights to $N$ RayWorker actors.
3. Compute: Each Worker calculates gradients on its own unique slice of data (Data Sharding).
4. Gather: The Server collects gradients from all workers.
5. Update: The Server averages the gradients ($\frac{1}{N} \sum g_i$) and updates the global model.

## Quick Start

1. Environment SetupIt is recommended to use Conda to manage C++/CUDA dependencies.
```bash
# create environment
conda create -n ray_dist_env python=3.10 -y
conda activate ray_dist_env

# install dependencies (ensure PyTorch has CUDA support)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "ray[default]" numpy pydantic tqdm
```

2. Running the System
To simulate a distributed cluster on your local machine:

```bash
python main_distributed.py
```

*By default, this spawns 2 Worker Nodes. You can modify `num_workers` in `main_distributed.py` to test scaling limits.*

## Observability & Performance

When running the training engine, Ray spins up a dashboard on localhost:8265.

### Key Metrics Monitored:

1. Actor Placement: Verifying workers are distributed across available cores.

2. Serialization Overhead: Monitoring the latency cost of sending weights vs. computing gradients.

3. Straggler Detection: Identifying if one worker is slowing down the synchronous update step.

## Future Improvements
**Asynchronous SGD:** Implement non-blocking updates to handle "straggler" workers in heterogeneous clusters.

**Fault Tolerance:** Add try/except blocks in the orchestration loop to restart workers if a node fails (a key feature of Ray).

**Real Data Pipeline:** Replace SyntheticDatasetHandler with a streaming S3 bucket loader for large-scale image processing.