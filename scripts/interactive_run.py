#!/usr/bin/env python3
"""Interactive pipeline runner.

Guides the user through all pipeline configuration, collecting SSH
credentials per node when distributed mode is selected. Credentials
are kept in memory only — never written to disk.

Usage:
  python scripts/interactive_run.py               # Start from scratch
  python scripts/interactive_run.py --test         # Pre-fill test mode
  python scripts/interactive_run.py --target exp1  # Pre-fill target
"""

import os
import sys
import getpass
import subprocess
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- Helpers ---

def ask_yn(prompt, default=True):
    """Ask a yes/no question. Returns bool."""
    suffix = "[Y/n]" if default else "[y/N]"
    resp = input(f"{prompt} {suffix}: ").strip().lower()
    if not resp:
        return default
    return resp in ("y", "yes")


def ask_str(prompt, default=""):
    """Ask for a string with a default."""
    display = f" [{default}]" if default else ""
    resp = input(f"{prompt}{display}: ").strip()
    return resp if resp else default


def ask_int(prompt, default):
    """Ask for an integer with a default."""
    resp = input(f"{prompt} [{default}]: ").strip()
    if not resp:
        return default
    return int(resp)


def ask_choice(prompt, choices, default):
    """Ask the user to choose from a list."""
    display = ", ".join(choices)
    resp = input(f"{prompt} ({display}) [{default}]: ").strip().lower()
    if not resp:
        return default
    if resp in choices:
        return resp
    print(f"  Invalid choice. Using default: {default}")
    return default


def _parse_override_values(extra_args):
    """Parse pre-set override args into a {key: value} dict."""
    vals = {}
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")
            # Check if it's a flag (no value) or has a value
            if i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
                vals[key] = extra_args[i + 1]
                i += 2
            else:
                vals[key] = True
                i += 1
        else:
            i += 1
    return vals


def _ask_override(pipeline_overrides, pre_vals, flag_name, label, default, typ):
    """Ask for a numeric/string override. Only adds to overrides if changed."""
    key = flag_name.replace("-", "_")
    pre_val = pre_vals.get(key)
    current = typ(pre_val) if pre_val is not None else default

    resp = input(f"  {label} [{current}]: ").strip()
    if resp:
        val = typ(resp)
        if val != default:
            # Remove any existing override for this flag
            _remove_flag(pipeline_overrides, f"--{flag_name}")
            pipeline_overrides.extend([f"--{flag_name}", str(val)])
    elif pre_val is not None and typ(pre_val) != default:
        pass  # Keep pre-set value (already in pipeline_overrides)


def _ask_override_choice(pipeline_overrides, pre_vals, flag_name, label, choices, default):
    """Ask for a choice override."""
    key = flag_name.replace("-", "_")
    pre_val = pre_vals.get(key)
    current = pre_val if pre_val in choices else default

    display = ", ".join(choices)
    resp = input(f"  {label} ({display}) [{current}]: ").strip().lower()
    if resp and resp in choices and resp != default:
        _remove_flag(pipeline_overrides, f"--{flag_name}")
        pipeline_overrides.extend([f"--{flag_name}", resp])
    elif resp and resp not in choices:
        print(f"    Invalid choice. Keeping: {current}")


def _ask_override_flag(pipeline_overrides, pre_vals, flag_name, label):
    """Ask for a boolean flag override."""
    key = flag_name.replace("-", "_")
    pre_val = pre_vals.get(key, False)
    current = bool(pre_val)

    enabled = ask_yn(f"  {label}?", default=current)
    if enabled:
        if f"--{flag_name}" not in pipeline_overrides:
            pipeline_overrides.append(f"--{flag_name}")
    else:
        _remove_flag(pipeline_overrides, f"--{flag_name}")


def _remove_flag(pipeline_overrides, flag):
    """Remove a flag and its value (if any) from overrides list."""
    while flag in pipeline_overrides:
        idx = pipeline_overrides.index(flag)
        pipeline_overrides.pop(idx)
        # Also remove the value if it follows and isn't another flag
        if idx < len(pipeline_overrides) and not pipeline_overrides[idx].startswith("--"):
            pipeline_overrides.pop(idx)


def collect_node_credentials():
    """Interactively collect SSH credentials for remote nodes.

    Returns list of dicts: [{address, username, password}, ...]
    """
    nodes = []
    print("\nEnter remote node addresses one at a time (empty to finish):")
    while True:
        addr = input(f"  Node {len(nodes) + 1} address (or Enter to finish): ").strip()
        if not addr:
            break
        username = ask_str(f"  SSH username for {addr}", default=getpass.getuser())
        password = getpass.getpass(f"  SSH password for {username}@{addr}: ")

        nodes.append({
            "address": addr,
            "username": username,
            "password": password,
        })
        print(f"  Added: {username}@{addr}")

    return nodes


def collect_node_credentials_mock():
    """Collect node addresses and usernames for mock mode (no passwords).

    Returns list of dicts: [{address, username, password}, ...]
    """
    nodes = []
    print("\nEnter remote node addresses one at a time (empty to finish):")
    while True:
        addr = input(f"  Node {len(nodes) + 1} address (or Enter to finish): ").strip()
        if not addr:
            break
        username = ask_str(f"  SSH username for {addr}", default=getpass.getuser())
        nodes.append({
            "address": addr,
            "username": username,
            "password": "(mock — not collected)",
        })
        print(f"  Added: {username}@{addr}")

    return nodes


def verify_node_connectivity(nodes):
    """Verify SSH connectivity to each node using paramiko. Returns (ok, failed)."""
    try:
        import paramiko
    except ImportError:
        print("  WARNING: paramiko not installed. Skipping connectivity check.")
        return nodes, []

    ok = []
    failed = []
    for node in nodes:
        addr = node["address"]
        print(f"  Testing {node['username']}@{addr}...", end=" ", flush=True)
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(
                addr,
                username=node["username"],
                password=node["password"],
                timeout=10,
            )
            client.exec_command("echo ok")
            client.close()
            print("OK")
            ok.append(node)
        except Exception as e:
            print(f"FAILED ({e})")
            failed.append(node)

    return ok, failed


def sync_to_node_paramiko(node, project_dir, data_dirs=None):
    """Sync code and data to a remote node via paramiko SFTP."""
    import paramiko
    import stat

    addr = node["address"]
    print(f"  Syncing to {node['username']}@{addr}...")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(addr, username=node["username"], password=node["password"], timeout=10)

    # Use rsync via SSH with sshpass if available, otherwise fall back to tar+ssh
    # sshpass approach is fastest for large codebases
    try:
        # Check if sshpass is available locally
        sshpass_check = subprocess.run(["which", "sshpass"], capture_output=True)
        has_sshpass = sshpass_check.returncode == 0

        if has_sshpass:
            # Use sshpass + rsync (fastest)
            target = f"{node['username']}@{addr}"
            env = os.environ.copy()
            env["SSHPASS"] = node["password"]
            rsync_cmd = [
                "sshpass", "-e", "rsync", "-az",
                "-e", "ssh -o StrictHostKeyChecking=no",
                "--exclude", ".venv/",
                "--exclude", "venv/",
                "--exclude", "__pycache__/",
                "--exclude", "*.pyc",
                "--exclude", "*-checkpoints/",
                "--exclude", "*-logs/",
                "--exclude", "checkpoints/",
                "--exclude", "checkpoints-test/",
                "--exclude", "logs/",
                "--exclude", "logs-test/",
                f"{project_dir}/", f"{target}:{project_dir}",
            ]
            subprocess.run(rsync_cmd, env=env, check=True)

            # Sync data dirs if requested
            if data_dirs:
                for data_dir in data_dirs:
                    src = os.path.join(project_dir, data_dir)
                    if os.path.exists(src):
                        subprocess.run(
                            ["sshpass", "-e", "rsync", "-az",
                             "-e", "ssh -o StrictHostKeyChecking=no",
                             f"{src}/", f"{target}:{src}"],
                            env=env, check=True,
                        )
            print(f"    Synced via rsync.")
        else:
            # Fallback: tar + ssh pipe
            exclude_args = " ".join([
                "--exclude=.venv", "--exclude=venv", "--exclude=__pycache__",
                "--exclude=*.pyc", "--exclude=*-checkpoints", "--exclude=*-logs",
                "--exclude=checkpoints", "--exclude=checkpoints-test",
                "--exclude=logs", "--exclude=logs-test",
            ])
            # Create remote dir and extract
            stdin, stdout, stderr = client.exec_command(f"mkdir -p {project_dir}")
            stdout.read()
            # Use tar pipe
            tar_cmd = f"cd {os.path.dirname(project_dir)} && tar czf - {exclude_args} {os.path.basename(project_dir)}"
            extract_cmd = f"cd {os.path.dirname(project_dir)} && tar xzf -"
            local_tar = subprocess.Popen(
                ["bash", "-c", tar_cmd],
                stdout=subprocess.PIPE,
            )
            stdin, stdout, stderr = client.exec_command(extract_cmd)
            stdin.write(local_tar.stdout.read())
            stdin.close()
            stdout.read()
            local_tar.wait()
            print(f"    Synced via tar pipe.")

    finally:
        client.close()


def run_remote_command(node, command, project_dir):
    """Run a command on a remote node via paramiko. Returns (stdout, stderr, exit_code)."""
    import paramiko

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        node["address"],
        username=node["username"],
        password=node["password"],
        timeout=10,
    )

    full_cmd = f"cd {project_dir} && {command}"
    stdin, stdout, stderr = client.exec_command(full_cmd, get_pty=True)
    out = stdout.read().decode()
    err = stderr.read().decode()
    exit_code = stdout.channel.recv_exit_status()
    client.close()
    return out, err, exit_code


# --- Interactive flow ---

def interactive_setup(pre_args, is_interactive=True):
    """Run configuration flow (interactive or mock validation).

    Args:
        pre_args: List of CLI args passed to the script (pre-fill values).
        is_interactive: If True, ask questions. If False, use pre-filled values only.

    Returns:
        config dict with all resolved settings and node_credentials list.
    """
    # Parse pre-filled args
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--nodes", type=str, default="")
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--mock", action="store_true")
    # Capture everything else as pipeline passthrough
    known, extra_args = parser.parse_known_args(pre_args)

    mock = known.mock

    print()
    print("=" * 55)
    if mock and not is_interactive:
        print("  SIMPLE-LLM — Mock Run (Dry Run)")
    elif mock:
        print("  SIMPLE-LLM — Interactive Pipeline Setup (Mock)")
    else:
        print("  SIMPLE-LLM — Interactive Pipeline Setup")
    print("=" * 55)

    # --- 1. Mode ---
    if is_interactive:
        print("\n--- Run Mode ---")
        test_mode = ask_yn("Run in test mode? (tiny model, synthetic data, <30s)",
                           default=known.test)
    else:
        test_mode = known.test

    # --- 2. Target ---
    if is_interactive:
        print("\n--- Experiment Target ---")
        if known.target:
            print(f"  Pre-set target: {known.target}")
            target = ask_str("Target name (Enter to keep, 'none' to clear)", default=known.target)
            if target.lower() == "none":
                target = ""
        else:
            target = ask_str("Target name for experiment isolation (Enter to skip)", default="")
    else:
        target = known.target or ""

    # --- 3. Distributed ---
    node_credentials = []
    nproc = known.nproc if known.nproc > 1 else 1
    sync_code = False
    sync_data = False

    if is_interactive:
        print("\n--- Distributed Training ---")
        distributed = ask_yn("Enable distributed training?", default=known.distributed)

        if distributed:
            nproc = ask_int("Processes per node", default=known.nproc if known.nproc > 1 else 2)
            use_remote = ask_yn("Use remote nodes (over LAN)?", default=bool(known.nodes))

            if use_remote:
                if mock:
                    node_credentials = collect_node_credentials_mock()
                else:
                    node_credentials = collect_node_credentials()

                if node_credentials and not mock:
                    print("\nVerifying SSH connectivity...")
                    ok_nodes, failed_nodes = verify_node_connectivity(node_credentials)

                    if failed_nodes:
                        print(f"\n  Could not connect to {len(failed_nodes)} node(s):")
                        for n in failed_nodes:
                            print(f"    - {n['username']}@{n['address']}")
                        if not ask_yn("Continue without failed nodes?", default=True):
                            print("Cancelled.")
                            sys.exit(0)
                        node_credentials = ok_nodes

                if node_credentials:
                    sync_code = ask_yn("Sync code to remote nodes?", default=True)
                    sync_data = ask_yn("Sync processed data to remote nodes?", default=True)
    else:
        distributed = known.distributed
        if distributed and known.nproc > 1:
            nproc = known.nproc
        # In non-interactive mode, build node_credentials from --nodes
        if distributed and known.nodes:
            for addr in [n.strip() for n in known.nodes.split(",") if n.strip()]:
                node_credentials.append({
                    "address": addr,
                    "username": "(from --ssh-user or current user)",
                    "password": "(not collected in non-interactive mode)",
                })
            sync_code = True
            sync_data = True

    # --- 4. Model/training overrides ---
    pipeline_overrides = list(extra_args)
    if is_interactive:
        # Parse any pre-set overrides so we can show them as defaults
        pre_override_vals = _parse_override_values(extra_args)

        print("\n--- Model Architecture ---")
        customize_model = ask_yn("Customize model architecture?", default=bool(
            pre_override_vals.get("d_model") or pre_override_vals.get("n_layers")
            or pre_override_vals.get("attention_type") or pre_override_vals.get("pos_emb_type")
        ))
        if customize_model:
            _ask_override(pipeline_overrides, pre_override_vals,
                          "d-model", "Model dimension", 256, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "n-layers", "Number of transformer layers", 6, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "n-head", "Number of attention heads", 8, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "block-size", "Context window size", 256, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "dropout", "Dropout rate", 0.1, float)
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "attention-type", "Attention type",
                                 ["standard", "flash", "mqa"], "standard")
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "pos-emb-type", "Position embedding",
                                 ["learned", "rope"], "learned")
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "init-type", "Weight initialization",
                                 ["gpt2", "t_fixup"], "gpt2")

        print("\n--- Training ---")
        customize_training = ask_yn("Customize training parameters?", default=bool(
            pre_override_vals.get("batch_size") or pre_override_vals.get("max_steps")
            or pre_override_vals.get("optimizer") or pre_override_vals.get("learning_rate")
        ))
        if customize_training:
            _ask_override(pipeline_overrides, pre_override_vals,
                          "batch-size", "Batch size", 64, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "max-steps", "Training steps", 10000, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "learning-rate", "Peak learning rate", 3e-4, float)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "weight-decay", "Weight decay", 0.1, float)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "grad-clip", "Gradient clip norm", 1.0, float)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "warmup-steps", "LR warmup steps", 500, int)
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "optimizer", "Optimizer",
                                 ["adamw", "lion"], "adamw")
            _ask_override(pipeline_overrides, pre_override_vals,
                          "grad-accum-steps", "Gradient accumulation steps", 1, int)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "label-smoothing", "Label smoothing", 0.0, float)
            _ask_override(pipeline_overrides, pre_override_vals,
                          "grad-noise", "Gradient noise stddev", 0.0, float)

        print("\n--- Experiments ---")
        customize_experiments = ask_yn("Enable experiment features?", default=bool(
            pre_override_vals.get("ema") or pre_override_vals.get("grad_checkpoint")
            or pre_override_vals.get("mixed_precision") or pre_override_vals.get("tensorboard")
        ))
        if customize_experiments:
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "ema", "EMA (exponential moving average for eval)")
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "grad-checkpoint", "Gradient checkpointing (save memory)")
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "mixed-precision", "Mixed precision",
                                 ["none", "fp16", "bf16"], "none")
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "cpu-offload", "CPU offload (optimizer states)")
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "dynamic-batching", "Dynamic batching by length")
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "dataset-caching", "Dataset caching in RAM")
            _ask_override_flag(pipeline_overrides, pre_override_vals,
                               "tensorboard", "TensorBoard logging")

        print("\n--- Tokenizer ---")
        customize_tokenizer = ask_yn("Customize tokenizer?", default=bool(
            pre_override_vals.get("vocab_size") or pre_override_vals.get("tokenizer_type")
        ))
        if customize_tokenizer:
            _ask_override(pipeline_overrides, pre_override_vals,
                          "vocab-size", "Vocabulary size", 3000, int)
            _ask_override_choice(pipeline_overrides, pre_override_vals,
                                 "tokenizer-type", "Tokenizer algorithm",
                                 ["bpe", "unigram", "byte"], "bpe")

        print("\n--- Data Loading ---")
        customize_data = ask_yn("Customize data loading?", default=bool(
            pre_override_vals.get("num_workers")
        ))
        if customize_data:
            _ask_override(pipeline_overrides, pre_override_vals,
                          "num-workers", "DataLoader workers (0=main thread)", 0, int)

    # --- 5. Summary & Confirm ---
    print()
    print("=" * 55)
    print("  Configuration Summary")
    print("=" * 55)
    print(f"  Test mode:        {'yes' if test_mode else 'no'}")
    print(f"  Target:           {target or '(default)'}")
    print(f"  Distributed:      {'yes' if distributed else 'no'}")
    if distributed:
        print(f"  Procs per node:   {nproc}")
        if node_credentials:
            print(f"  Remote nodes:     {len(node_credentials)}")
            for n in node_credentials:
                print(f"    - {n['username']}@{n['address']}")
            print(f"  Sync code:        {'yes' if sync_code else 'no'}")
            print(f"  Sync data:        {'yes' if sync_data else 'no'}")
        else:
            print(f"  Remote nodes:     none (local only)")
    if pipeline_overrides:
        print(f"  Overrides:        {' '.join(pipeline_overrides)}")
    print()

    config = {
        "test": test_mode,
        "target": target,
        "distributed": distributed,
        "nproc": nproc,
        "node_credentials": node_credentials,
        "sync_code": sync_code,
        "sync_data": sync_data,
        "pipeline_overrides": pipeline_overrides,
        "mock": mock,
    }

    if mock:
        # Validate config and show what would happen
        print("  [MOCK] This is a dry run. No pipeline steps will execute.")
        print()
        _show_mock_pipeline(config)
        return config

    if is_interactive:
        if not ask_yn("Proceed with this configuration?", default=True):
            print("Cancelled.")
            sys.exit(0)

    return config


# --- Mock pipeline ---

def _show_mock_pipeline(config):
    """Show simulated pipeline execution without running anything."""
    import time

    test = config["test"]
    target = config["target"]
    distributed = config["distributed"]
    nproc = config["nproc"]
    node_credentials = config["node_credentials"]
    pipeline_overrides = config["pipeline_overrides"]

    # Determine directories
    if target:
        raw_dir = f"data/{target}-raw"
        proc_dir = f"data/{target}-processed"
        tok_dir = f"data/{target}-tokenizer"
        ckpt_dir = f"{target}-checkpoints"
        log_dir = f"{target}-logs"
    elif test:
        raw_dir = "data/test-raw"
        proc_dir = "data/test-processed"
        tok_dir = "data/test-tokenizer"
        ckpt_dir = "checkpoints-test"
        log_dir = "logs-test"
    else:
        raw_dir = "data/raw"
        proc_dir = "data/processed"
        tok_dir = "data/tokenizer"
        ckpt_dir = "checkpoints"
        log_dir = "logs"

    # Build equivalent command
    cmd_parts = ["./run.sh"]
    if test:
        cmd_parts.append("--test")
    if target:
        cmd_parts.extend(["--target", target])
    if distributed:
        cmd_parts.append("--distributed")
        cmd_parts.extend(["--nproc", str(nproc)])
        if node_credentials:
            addrs = ",".join(n["address"] for n in node_credentials)
            cmd_parts.extend(["--nodes", addrs])
    cmd_parts.extend(pipeline_overrides)

    print("=" * 55)
    print("  Simulated Pipeline Execution")
    print("=" * 55)
    print()
    print(f"  Equivalent command:")
    print(f"    {' '.join(cmd_parts)}")
    print()
    print(f"  Directories:")
    print(f"    Raw data:     {raw_dir}")
    print(f"    Processed:    {proc_dir}")
    print(f"    Tokenizer:    {tok_dir}")
    print(f"    Checkpoints:  {ckpt_dir}")
    print(f"    Logs:         {log_dir}")
    print()

    # Check what already exists
    existing = []
    missing = []
    for d in [raw_dir, proc_dir, tok_dir, ckpt_dir, log_dir]:
        full = os.path.join(PROJECT_DIR, d)
        if os.path.exists(full):
            existing.append(d)
        else:
            missing.append(d)

    if existing:
        print(f"  Existing directories:")
        for d in existing:
            print(f"    [EXISTS] {d}")
    if missing:
        print(f"  Will be created:")
        for d in missing:
            print(f"    [NEW]    {d}")
    print()

    # Simulate pipeline steps
    steps = []

    # Step 1
    try:
        import torch, tokenizers, numpy, tqdm, requests, matplotlib
        steps.append(("Step 1: Check Setup", "SKIP", "Dependencies already installed"))
    except ImportError:
        steps.append(("Step 1: Check Setup", "RUN", "Will install missing dependencies"))

    # Step 2a
    train_file = os.path.join(PROJECT_DIR, raw_dir, "TinyStoriesV2-GPT4-train.txt")
    if os.path.exists(train_file):
        steps.append(("Step 2a: Download Data", "SKIP", "Data already downloaded"))
    elif test:
        steps.append(("Step 2a: Generate Synthetic Data", "RUN", "~100 template stories, <1s"))
    else:
        steps.append(("Step 2a: Download Data", "RUN", "TinyStoriesV2 from HuggingFace, ~10-20min"))

    # Step 2b
    train_npy = os.path.join(PROJECT_DIR, proc_dir, "train.npy")
    if os.path.exists(train_npy):
        steps.append(("Step 2b: Prepare Data", "SKIP", "Tokenized data exists"))
    elif test:
        steps.append(("Step 2b: Prepare Data", "RUN", "Tokenize synthetic data, <5s"))
    else:
        steps.append(("Step 2b: Prepare Data", "RUN", "Train tokenizer + encode, ~5-10min"))

    # Step 3 & 4
    if test:
        train_desc = "20 steps, tiny model"
    else:
        train_desc = "10,000 steps"

    if distributed:
        total_workers = nproc * (1 + len(node_credentials))
        if node_credentials:
            train_desc += f", {total_workers} workers across {1 + len(node_credentials)} nodes"
        else:
            train_desc += f", {nproc} local workers (CPU, Gloo)"
    else:
        train_desc += ", single process"

    # Check if training is done
    ckpt_path = os.path.join(PROJECT_DIR, ckpt_dir)
    if test:
        import glob
        done = bool(glob.glob(os.path.join(ckpt_path, "step_000020_*.pt")))
    else:
        import glob
        done = bool(glob.glob(os.path.join(ckpt_path, "step_010000_*.pt")))

    if done and not target:
        steps.append(("Step 3 & 4: Train Model", "SKIP", "Final checkpoint exists"))
    else:
        if test:
            steps.append(("Step 3 & 4: Train Model", "RUN", f"{train_desc}, <10s"))
        else:
            steps.append(("Step 3 & 4: Train Model", "RUN", f"{train_desc}"))

    # Step 5
    if test:
        steps.append(("Step 5: Evaluate & Generate", "RUN", "2 val batches, 1 test batch, 2 prompts, <5s"))
    else:
        steps.append(("Step 5: Evaluate & Generate", "RUN", "Full eval + 5 prompts x 3 temperatures"))

    # Print simulated steps
    print("  Pipeline steps:")
    for step_name, action, desc in steps:
        marker = "[SKIP]" if action == "SKIP" else "[ GO ]"
        print(f"    {marker} {step_name}")
        print(f"           {desc}")
    print()

    # Estimated timing
    if test:
        print("  Estimated total time: <30 seconds")
    else:
        if distributed and (node_credentials or nproc > 1):
            print("  Estimated total time: varies (distributed reduces training & eval)")
        else:
            print("  Estimated total time: 3-5 hours (full pipeline)")
    print()

    # Pipeline overrides
    if pipeline_overrides:
        print("  Active overrides:")
        i = 0
        while i < len(pipeline_overrides):
            arg = pipeline_overrides[i]
            if arg.startswith("--") and i + 1 < len(pipeline_overrides) and not pipeline_overrides[i + 1].startswith("--"):
                print(f"    {arg} = {pipeline_overrides[i + 1]}")
                i += 2
            else:
                print(f"    {arg}")
                i += 1
        print()

    print("=" * 55)
    print("  [MOCK] Dry run complete. Nothing was executed.")
    print("  Remove --mock to run the actual pipeline.")
    print("=" * 55)


# --- Pipeline execution ---

def build_pipeline_args(config):
    """Build CLI args for pipeline scripts from config."""
    args = []
    if config["test"]:
        args.append("--test")
    if config["target"]:
        args.extend(["--target", config["target"]])
    args.extend(config["pipeline_overrides"])
    return args


def run_pipeline(config):
    """Execute the full pipeline with the resolved configuration."""
    if config.get("mock"):
        return  # Mock output already shown in interactive_setup
    pipeline_args = build_pipeline_args(config)
    test = config["test"]
    target = config["target"]

    # Determine directories (mirror run.sh logic)
    if target:
        raw_dir = f"data/{target}-raw"
        proc_dir = f"data/{target}-processed"
        tok_dir = f"data/{target}-tokenizer"
        ckpt_dir = f"{target}-checkpoints"
    elif test:
        raw_dir = "data/test-raw"
        proc_dir = "data/test-processed"
        tok_dir = "data/test-tokenizer"
        ckpt_dir = "checkpoints-test"
    else:
        raw_dir = "data/raw"
        proc_dir = "data/processed"
        tok_dir = "data/tokenizer"
        ckpt_dir = "checkpoints"

    def run_step(desc, cmd):
        print(f"\n=== {desc} ===")
        result = subprocess.run(cmd, cwd=PROJECT_DIR)
        if result.returncode != 0:
            print(f"ERROR: {desc} failed with exit code {result.returncode}")
            sys.exit(result.returncode)

    # Step 1: Check setup
    print("\n=== Checking pipeline state ===")
    try:
        subprocess.run(
            [sys.executable, "-c",
             "import torch, tokenizers, numpy, tqdm, requests, matplotlib"],
            cwd=PROJECT_DIR, check=True, capture_output=True,
        )
        print("[SKIP] Step 1: Setup already complete")
    except subprocess.CalledProcessError:
        run_step("Step 1: Check Setup",
                 [sys.executable, "scripts/check_setup.py"])

    # Step 2a: Download data
    train_file = os.path.join(PROJECT_DIR, raw_dir, "TinyStoriesV2-GPT4-train.txt")
    valid_file = os.path.join(PROJECT_DIR, raw_dir, "TinyStoriesV2-GPT4-valid.txt")
    if os.path.exists(train_file) and os.path.exists(valid_file):
        print("[SKIP] Step 2a: Data already downloaded")
    else:
        run_step("Step 2a: Download Data",
                 [sys.executable, "scripts/download_data.py"] + pipeline_args)

    # Step 2b: Prepare data
    train_npy = os.path.join(PROJECT_DIR, proc_dir, "train.npy")
    tok_json = os.path.join(PROJECT_DIR, tok_dir, "tokenizer.json")
    if os.path.exists(train_npy) and os.path.exists(tok_json):
        print("[SKIP] Step 2b: Data already prepared")
    else:
        run_step("Step 2b: Prepare Data (Tokenize & Encode)",
                 [sys.executable, "scripts/prepare_data.py"] + pipeline_args)

    # Step 3 & 4: Train
    print(f"\n=== Step 3 & 4: Train Model ===")
    if config["distributed"]:
        _run_distributed_training(config, pipeline_args)
    else:
        result = subprocess.run(
            [sys.executable, "scripts/train.py"] + pipeline_args,
            cwd=PROJECT_DIR,
        )
        if result.returncode != 0:
            print(f"ERROR: Training failed with exit code {result.returncode}")
            sys.exit(result.returncode)

    # Step 5: Evaluate
    run_step("Step 5: Evaluate & Generate",
             [sys.executable, "scripts/evaluate.py"] + pipeline_args)

    print()
    if test:
        print("Test run complete! All pipeline stages validated.")
    elif target:
        print(f"Experiment '{target}' complete!")
        print(f"  Checkpoints: {ckpt_dir}/")
    else:
        print("Done! Check checkpoints/ for saved models and logs/ for training logs.")


def _run_distributed_training(config, pipeline_args):
    """Handle distributed training with credentials in memory."""
    node_credentials = config["node_credentials"]
    nproc = config["nproc"]

    # Sync code/data to remote nodes
    if node_credentials and (config["sync_code"] or config["sync_data"]):
        data_dirs = None
        if config["sync_data"]:
            target = config["target"]
            if target:
                data_dirs = [f"data/{target}-processed", f"data/{target}-tokenizer"]
            elif config["test"]:
                data_dirs = ["data/test-processed", "data/test-tokenizer"]
            else:
                data_dirs = ["data/processed", "data/tokenizer"]

        for node in node_credentials:
            sync_to_node_paramiko(node, PROJECT_DIR, data_dirs=data_dirs)

    if not node_credentials:
        # Local-only distributed
        if nproc <= 1:
            result = subprocess.run(
                [sys.executable, "scripts/train.py"] + pipeline_args,
                cwd=PROJECT_DIR,
            )
        else:
            result = subprocess.run(
                [sys.executable, "scripts/distributed_run.py",
                 "--nproc", str(nproc), "--"] + pipeline_args,
                cwd=PROJECT_DIR,
            )
        if result.returncode != 0:
            print(f"ERROR: Training failed with exit code {result.returncode}")
            sys.exit(result.returncode)
        return

    # Multi-node distributed with paramiko
    _run_multinode_paramiko(config, pipeline_args)


def _run_multinode_paramiko(config, pipeline_args):
    """Orchestrate multi-node training using paramiko for SSH."""
    import paramiko
    import threading
    import socket

    node_credentials = config["node_credentials"]
    nproc = config["nproc"]

    # Get local IP for master
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        master_addr = s.getsockname()[0]
        s.close()
    except Exception:
        master_addr = "127.0.0.1"

    master_port = 29500

    # Include local node as node 0
    all_nodes = [{"address": master_addr, "local": True}] + \
                [dict(n, local=False) for n in node_credentials]
    nnodes = len(all_nodes)
    world_size = nproc * nnodes

    print(f"\nDistributed training configuration:")
    print(f"  Master:     {master_addr}:{master_port}")
    print(f"  Nodes:      {nnodes} ({len(node_credentials)} remote)")
    print(f"  Processes:  {nproc} per node, {world_size} total")
    print()

    pipeline_args_str = " ".join(pipeline_args)

    # Launch on each node
    threads = []
    results = {}

    def run_on_node(node_rank, node_info):
        env_prefix = (
            f"MASTER_ADDR={master_addr} "
            f"MASTER_PORT={master_port} "
            f"WORLD_SIZE={world_size} "
            f"NODE_RANK={node_rank} "
            f"NPROC_PER_NODE={nproc}"
        )
        cmd = (
            f"{env_prefix} {sys.executable} scripts/distributed_run.py "
            f"--mode worker --nproc {nproc} -- {pipeline_args_str}"
        )

        if node_info.get("local"):
            print(f"  [Node {node_rank}] Starting locally...")
            result = subprocess.run(
                ["bash", "-c", f"cd {PROJECT_DIR} && {cmd}"],
                cwd=PROJECT_DIR,
            )
            results[node_rank] = result.returncode
        else:
            addr = node_info["address"]
            print(f"  [Node {node_rank}] Starting on {addr}...")
            try:
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                client.connect(
                    addr,
                    username=node_info["username"],
                    password=node_info["password"],
                    timeout=30,
                )

                full_cmd = f"cd {PROJECT_DIR} && {cmd}"
                stdin, stdout, stderr = client.exec_command(full_cmd, get_pty=True)

                # Stream output
                for line in stdout:
                    print(f"  [Node {node_rank}] {line.strip()}")

                exit_code = stdout.channel.recv_exit_status()
                client.close()
                results[node_rank] = exit_code
            except Exception as e:
                print(f"  [Node {node_rank}] ERROR: {e}")
                results[node_rank] = 1

    for node_rank, node_info in enumerate(all_nodes):
        t = threading.Thread(target=run_on_node, args=(node_rank, node_info))
        threads.append(t)
        t.start()

    # Wait for all
    print("\nWaiting for all nodes to complete...")
    for t in threads:
        t.join()

    # Report
    failed = []
    for node_rank, exit_code in sorted(results.items()):
        node_info = all_nodes[node_rank]
        addr = "localhost" if node_info.get("local") else node_info["address"]
        status = "OK" if exit_code == 0 else f"FAILED (exit {exit_code})"
        print(f"  [Node {node_rank}] {addr}: {status}")
        if exit_code != 0:
            failed.append(addr)

    if failed:
        print(f"\nERROR: Training failed on nodes: {', '.join(failed)}")
        sys.exit(1)
    print("\nDistributed training complete.")


# --- Main ---

def main():
    # All args passed through from run.sh
    pre_args = sys.argv[1:]

    # Determine if we're in interactive mode
    is_interactive = "-i" in pre_args

    # Remove -i from args (we handle it here)
    pre_args = [a for a in pre_args if a != "-i"]

    config = interactive_setup(pre_args, is_interactive=is_interactive)
    run_pipeline(config)


if __name__ == "__main__":
    main()
