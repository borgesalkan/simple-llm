# Distributed Training

## Overview

simple-llm supports distributed training via PyTorch's DistributedDataParallel (DDP) over the Gloo backend. This enables training across multiple CPU processes, either locally or across multiple machines via SSH.

**Important:** DDP does not support MPS (Apple GPU). Distributed mode runs on CPU only. For single-machine training, MPS is faster — use distributed mode only for multi-node scaling.

## Quick Start

```bash
# Local: 2 workers on this machine
./run.sh --distributed --nproc 2 --target dist-test

# Multi-node: 2 machines, 2 workers each
./run.sh --distributed --nodes 192.168.1.10,192.168.1.11 --nproc 2 \
    --ssh-user myuser --sync-data --target multi-node-test

# Interactive setup (prompts for SSH credentials per node)
./run.sh -i --distributed
```

## How It Works

### Local Distributed (mp.spawn)

When `--distributed --nproc N` is used without `--nodes`:

1. `run.sh` calls `scripts/distributed_run.py`
2. The orchestrator uses `torch.multiprocessing.spawn` to launch N workers
3. Each worker sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT`
4. Workers initialize a Gloo process group and train with DDP

We use `mp.spawn` instead of `torchrun` because torchrun's c10d rendezvous backend segfaults on macOS.

### Multi-Node Distributed (SSH)

When `--nodes ADDRS` is provided:

1. The orchestrator determines the master node (local machine added if not in the list)
2. Optional: rsync code and/or data to remote nodes
3. For each node, launches a worker process via SSH:
   - Local nodes: direct `subprocess.Popen`
   - Remote nodes: `ssh target "cd project && env_vars python distributed_run.py --mode worker ..."`
4. Each node's worker uses `mp.spawn` to launch `nproc` local processes
5. Global rank = `node_rank * nproc_per_node + local_rank`

### Interactive Distributed (Paramiko)

When using `-i` (interactive mode) with distributed training:

1. Interactive prompts ask for each node's IP address
2. For each node, prompts for SSH username and password (via `getpass`)
3. Credentials are held in memory only — never written to disk
4. Connectivity is verified with paramiko before training starts
5. File sync uses `sshpass + rsync` or falls back to `tar | ssh tar`
6. Remote processes are launched via paramiko SSH sessions in threads

Install paramiko for interactive distributed: `pip install paramiko`

## Architecture

### DDP Utilities (`src/training/distributed.py`)

```python
setup_distributed()     # Init Gloo process group from env vars → (rank, world_size)
cleanup_distributed()   # Destroy process group
wrap_model_ddp(model)   # Forces CPU, wraps in DDP
is_main_rank(rank)      # True if rank == 0
is_distributed_env()    # True if RANK/WORLD_SIZE in env
broadcast_object(obj)   # Broadcast Python object across ranks
```

### Rank Gating

Only rank 0 performs:
- Logging to stdout and log files
- Saving checkpoints
- TensorBoard writing
- Progress bars (tqdm)

All ranks perform:
- Forward/backward passes
- Gradient synchronization (automatic via DDP)
- Evaluation (batch sharding + all-reduce)

### Checkpoint Handling

Checkpoints are saved by rank 0 only, using the unwrapped model state dict (no `module.` prefix). This makes checkpoints portable between single-process and distributed modes.

DDP wrapping happens **after** checkpoint resume to avoid key mismatch:
```
1. Create model
2. Create optimizer
3. Resume from checkpoint (loads into unwrapped model)
4. Wrap model in DDP
```

### Distributed Evaluation

`evaluate_all()` in `src/evaluation/metrics.py` supports distributed evaluation:
- Each rank processes batches where `batch_idx % world_size == rank`
- Loss, token count, and correct predictions are aggregated via `dist.all_reduce(SUM)`
- Final metrics are computed from aggregated totals

## CLI Reference

| Flag | Description |
|------|-------------|
| `--distributed` | Enable distributed mode |
| `--nodes ADDRS` | Comma-separated node IPs (implies `--distributed`) |
| `--nproc N` | Processes per node (default: 1) |
| `--ssh-user USER` | SSH username for remote nodes (key-based auth) |
| `--sync-code` | Rsync project code to remote nodes |
| `--sync-data` | Rsync processed data to remote nodes |

### Sync Details

**`--sync-code`**: Uses rsync to copy the project directory (excluding `.venv/`, `__pycache__/`, checkpoints, logs) to each remote node.

**`--sync-data`**: Rsyncs the processed data and tokenizer directories to each remote node. Automatically uses the correct target-prefixed directories if `--target` is specified.

## Network Requirements

- All nodes must be on the same LAN (or have direct connectivity)
- Port 29500 (default master port) must be open
- SSH access from the master node to all worker nodes
- For `--ssh-user`: key-based authentication required
- For interactive mode (`-i`): password-based authentication via paramiko

## Troubleshooting

**"torchrun segfaults on macOS"**
This is a known issue with the c10d rendezvous backend on macOS. simple-llm uses `mp.spawn` instead, which works reliably.

**"DDP does not support MPS"**
PyTorch's DDP requires NCCL (GPU) or Gloo (CPU). MPS is not supported. Distributed mode forces CPU. For single-machine training, use non-distributed mode with MPS.

**"Connection refused" on multi-node**
Ensure port 29500 is open on the master node, and all nodes can reach the master's IP. Test with: `ssh user@node "echo ok"`

**Checkpoint `module.` prefix errors**
This happens if DDP wrapping order is wrong. The trainer handles this automatically — DDP wrapping occurs after checkpoint resume.

**"paramiko not installed"**
Interactive distributed mode requires paramiko: `pip install paramiko`. Non-interactive distributed mode uses SSH key-based auth and doesn't need paramiko.
