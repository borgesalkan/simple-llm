#!/usr/bin/env python3
"""Distributed training orchestrator.

Handles local multi-process (mp.spawn) and multi-node (SSH) training.
For interactive setup with per-node credentials, use interactive_run.py.

Usage:
  # Local-only (CPU workers via mp.spawn)
  python scripts/distributed_run.py --nproc 2 -- --test

  # Multi-node via SSH key-based auth
  python scripts/distributed_run.py --nodes 192.168.1.10,192.168.1.11 --ssh-user user -- --test

  # Worker mode (internal, launched by orchestrator on each node)
  MASTER_ADDR=... python scripts/distributed_run.py --mode worker --nproc 2 -- --test
"""

import os
import sys
import argparse
import subprocess
import socket

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def get_local_ip():
    """Get this machine's LAN IP address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def parse_nodes(nodes_str):
    """Parse comma-separated node addresses into a list."""
    if not nodes_str:
        return []
    return [n.strip() for n in nodes_str.split(",") if n.strip()]


def _worker_fn(rank, world_size, pipeline_args, master_addr, master_port):
    """Worker function for mp.spawn — each worker runs train.py logic."""
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    import torch
    from configs.model_config import get_configs, add_experiment_args, args_to_overrides
    from src.model.transformer import GPT
    from src.training.trainer import Trainer

    parser = argparse.ArgumentParser()
    add_experiment_args(parser)
    args = parser.parse_args(pipeline_args)

    torch.manual_seed(42 + rank)

    model_config, training_config, data_config = get_configs(
        test=args.test, target=args.target, **args_to_overrides(args)
    )

    for split in ["train", "valid"]:
        path = os.path.join(data_config.processed_dir, f"{split}.npy")
        if not os.path.exists(path):
            if rank == 0:
                print(f"Error: {path} not found.")
            return

    if rank == 0:
        print("Building model...")
    model = GPT(model_config)
    if rank == 0:
        print(f"Parameters: {model.count_parameters():,}")
        os.makedirs(training_config.log_dir, exist_ok=True)

    trainer = Trainer(model, model_config, training_config, data_config)

    if training_config.profile:
        trainer.profile()
        return

    trainer.train()


def _worker_fn_multinode(rank, nproc, pipeline_args, master_addr, master_port):
    """Worker for multi-node: computes global rank from env vars."""
    node_rank = int(os.environ.get("NODE_RANK", 0))
    nproc_per_node = int(os.environ.get("NPROC_PER_NODE", nproc))
    world_size = int(os.environ.get("WORLD_SIZE", nproc))
    global_rank = node_rank * nproc_per_node + rank

    os.environ["RANK"] = str(global_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    import torch
    from configs.model_config import get_configs, add_experiment_args, args_to_overrides
    from src.model.transformer import GPT
    from src.training.trainer import Trainer

    parser = argparse.ArgumentParser()
    add_experiment_args(parser)
    args = parser.parse_args(pipeline_args)

    torch.manual_seed(42 + global_rank)

    model_config, training_config, data_config = get_configs(
        test=args.test, target=args.target, **args_to_overrides(args)
    )

    for split in ["train", "valid"]:
        path = os.path.join(data_config.processed_dir, f"{split}.npy")
        if not os.path.exists(path):
            if global_rank == 0:
                print(f"Error: {path} not found.")
            return

    if global_rank == 0:
        print("Building model...")
    model = GPT(model_config)
    if global_rank == 0:
        print(f"Parameters: {model.count_parameters():,}")
        os.makedirs(training_config.log_dir, exist_ok=True)

    trainer = Trainer(model, model_config, training_config, data_config)
    if training_config.profile:
        trainer.profile()
        return
    trainer.train()


def run_local_spawn(nproc, pipeline_args, master_port=29500):
    """Run locally using torch.multiprocessing.spawn."""
    import torch.multiprocessing as mp

    print(f"Running locally with {nproc} workers (mp.spawn, Gloo/CPU)...")
    mp.spawn(
        _worker_fn,
        args=(nproc, pipeline_args, "127.0.0.1", master_port),
        nprocs=nproc,
        join=True,
    )


def run_distributed_ssh(nodes, nproc_per_node, pipeline_args, project_dir,
                        ssh_user=None, master_port=29500):
    """Run distributed training across multiple nodes via SSH (key-based auth).

    For password-based SSH, use interactive_run.py which handles credentials
    via paramiko.
    """
    master_addr = get_local_ip()
    nnodes = len(nodes)
    world_size = nproc_per_node * nnodes

    print(f"\nDistributed training configuration:")
    print(f"  Master:     {master_addr}:{master_port}")
    print(f"  Nodes:      {', '.join(nodes)}")
    print(f"  Processes:  {nproc_per_node} per node, {world_size} total")
    print()

    processes = []
    for node_rank, node in enumerate(nodes):
        is_local = node in ("localhost", "127.0.0.1", master_addr)

        env_prefix = (
            f"MASTER_ADDR={master_addr} "
            f"MASTER_PORT={master_port} "
            f"WORLD_SIZE={world_size} "
            f"NODE_RANK={node_rank} "
            f"NPROC_PER_NODE={nproc_per_node}"
        )

        python_cmd = (
            f"cd {project_dir} && "
            f"{env_prefix} "
            f"{sys.executable} scripts/distributed_run.py "
            f"--mode worker --nproc {nproc_per_node} "
            f"-- {' '.join(pipeline_args)}"
        )

        if is_local:
            print(f"  [Node {node_rank}] Starting locally...")
            proc = subprocess.Popen(
                ["bash", "-c", python_cmd],
                cwd=project_dir,
            )
        else:
            target = f"{ssh_user}@{node}" if ssh_user else node
            print(f"  [Node {node_rank}] Starting on {node}...")
            proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                 target, python_cmd],
            )

        processes.append((node_rank, node, proc))

    print("\nWaiting for all nodes to complete...")
    failed = []
    for node_rank, node, proc in processes:
        returncode = proc.wait()
        status = "OK" if returncode == 0 else f"FAILED (exit {returncode})"
        print(f"  [Node {node_rank}] {node}: {status}")
        if returncode != 0:
            failed.append(node)

    if failed:
        print(f"\nERROR: Training failed on nodes: {', '.join(failed)}")
        return 1
    print("\nDistributed training complete.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Distributed training orchestrator",
        usage="%(prog)s [OPTIONS] -- [PIPELINE_ARGS]",
    )
    parser.add_argument("--nodes", type=str, default="",
                        help="Comma-separated node addresses (empty = local only)")
    parser.add_argument("--nproc", type=int, default=1,
                        help="Number of processes per node (default: 1)")
    parser.add_argument("--ssh-user", type=str, default=None,
                        help="SSH username for remote nodes (key-based auth)")
    parser.add_argument("--master-port", type=int, default=29500,
                        help="Master port for distributed communication")
    parser.add_argument("--sync-code", action="store_true",
                        help="Rsync code to remote nodes before running")
    parser.add_argument("--sync-data", action="store_true",
                        help="Rsync processed data to remote nodes")
    parser.add_argument("--mode", type=str, default="orchestrator",
                        choices=["orchestrator", "worker"],
                        help=argparse.SUPPRESS)

    # Split args at '--'
    argv = sys.argv[1:]
    if "--" in argv:
        split_idx = argv.index("--")
        orch_args = argv[:split_idx]
        pipeline_args = argv[split_idx + 1:]
    else:
        orch_args = argv
        pipeline_args = []

    args = parser.parse_args(orch_args)
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Worker mode: launched on each node by orchestrator
    if args.mode == "worker":
        import torch.multiprocessing as mp
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        master_port = int(os.environ.get("MASTER_PORT", args.master_port))
        mp.spawn(
            _worker_fn_multinode,
            args=(args.nproc, pipeline_args, master_addr, master_port),
            nprocs=args.nproc,
            join=True,
        )
        return

    nodes = parse_nodes(args.nodes)

    # Sync via rsync (SSH key-based auth only)
    if nodes and (args.sync_code or args.sync_data):
        local_ip = get_local_ip()
        remote_nodes = [n for n in nodes
                        if n not in ("localhost", "127.0.0.1", local_ip)]
        if remote_nodes:
            if args.sync_code:
                print("Syncing code to remote nodes...")
                for node in remote_nodes:
                    target = f"{args.ssh_user}@{node}" if args.ssh_user else node
                    remote_dir = f"{target}:{project_dir}"
                    subprocess.run([
                        "rsync", "-az", "--delete",
                        "--exclude", ".venv/", "--exclude", "venv/",
                        "--exclude", "__pycache__/", "--exclude", "*.pyc",
                        "--exclude", "*-checkpoints/", "--exclude", "*-logs/",
                        "--exclude", "checkpoints/", "--exclude", "checkpoints-test/",
                        "--exclude", "logs/", "--exclude", "logs-test/",
                        f"{project_dir}/", remote_dir,
                    ], check=True)
                    print(f"  Synced code to {node}")

            if args.sync_data:
                data_dirs = ["data/processed", "data/tokenizer"]
                for i, a in enumerate(pipeline_args):
                    if a == "--target" and i + 1 < len(pipeline_args):
                        t = pipeline_args[i + 1]
                        data_dirs = [f"data/{t}-processed", f"data/{t}-tokenizer"]
                for node in remote_nodes:
                    target = f"{args.ssh_user}@{node}" if args.ssh_user else node
                    for d in data_dirs:
                        src = os.path.join(project_dir, d)
                        if os.path.exists(src):
                            subprocess.run(
                                ["rsync", "-az", f"{src}/", f"{target}:{src}"],
                                check=True,
                            )
                    print(f"  Synced data to {node}")

    # Decide execution mode
    local_ip = get_local_ip()
    is_local_only = (
        not nodes
        or (len(nodes) == 1 and nodes[0] in ("localhost", "127.0.0.1", local_ip))
    )

    if is_local_only:
        if args.nproc <= 1:
            print("Single process — running directly.")
            cmd = [sys.executable, "scripts/train.py"] + pipeline_args
            result = subprocess.run(cmd, cwd=project_dir)
            sys.exit(result.returncode)
        else:
            run_local_spawn(args.nproc, pipeline_args, args.master_port)
    else:
        if local_ip not in nodes and "localhost" not in nodes and "127.0.0.1" not in nodes:
            nodes.insert(0, local_ip)
            print(f"Added local node ({local_ip}) as master.")

        rc = run_distributed_ssh(
            nodes, args.nproc, pipeline_args, project_dir,
            ssh_user=args.ssh_user, master_port=args.master_port,
        )
        sys.exit(rc)


if __name__ == "__main__":
    main()
