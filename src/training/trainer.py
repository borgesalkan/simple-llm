"""Training loop for the GPT model with full experiment support.

Supports single-node and distributed (DDP) training via torchrun.
"""

import os
import time
import math
import torch
import torch.distributed as dist

from src.data.dataset import create_dataloader
from src.training.distributed import (
    setup_distributed, cleanup_distributed, is_distributed_env,
    wrap_model_ddp, is_main_rank,
)


class Trainer:
    """Handles training loop, evaluation, checkpointing, and logging.

    Supports: gradient accumulation, mixed precision, EMA, Lion optimizer,
    gradient noise, gradient checkpointing, CPU offloading, TensorBoard,
    dynamic batching, dataset caching, and profiling.
    """

    def __init__(self, model, model_config, training_config, data_config):
        self.mc = model_config
        self.tc = training_config
        self.dc = data_config

        # Distributed setup
        self.rank, self.world_size = setup_distributed()
        self.is_distributed = self.world_size > 1

        # In distributed mode, force CPU (MPS not supported by DDP)
        if self.is_distributed:
            self.device = torch.device("cpu")
            model = model.cpu()
            if is_main_rank(self.rank):
                print(f"Distributed mode: {self.world_size} ranks (CPU, Gloo backend)")
        else:
            self.device = self._get_device()
            model.to(self.device)

        self.model = model

        # Inject training-time model behaviors
        self.model.label_smoothing = self.tc.label_smoothing
        self.model.use_grad_checkpoint = self.tc.grad_checkpoint

        # Mixed precision
        self.use_amp = self.tc.mixed_precision != "none"
        if self.use_amp:
            dtype = torch.float16 if self.tc.mixed_precision == "fp16" else torch.bfloat16
            self.amp_dtype = dtype
            device_type = self.device.type
            # MPS does not support torch.amp.autocast; fall back to manual casting
            if device_type == "mps":
                print(f"Note: MPS does not support autocast. Using manual {self.tc.mixed_precision} casting.")
                self.autocast_ctx = None
                self.use_amp = False  # disable autocast path, keep dtype for manual use
            else:
                self.autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=dtype)
            # GradScaler only effective on CUDA with fp16
            use_scaler = self.tc.mixed_precision == "fp16" and device_type == "cuda"
            self.scaler = torch.amp.GradScaler(enabled=use_scaler)
        else:
            self.scaler = None

        # Optimizer
        self.optimizer = self._create_optimizer()

        # EMA
        self.ema = None
        if self.tc.ema:
            from src.training.ema import EMA
            self.ema = EMA(self.model, decay=self.tc.ema_decay)

        # Dynamic batching flag
        self.dynamic_batching = self.dc.dynamic_batching

        # Dataloaders
        self.train_loader = create_dataloader(
            os.path.join(self.dc.processed_dir, "train.npy"),
            self.mc.block_size,
            self.tc.batch_size,
            shuffle=True,
            num_workers=self.tc.num_workers,
            dynamic_batching=self.dc.dynamic_batching,
            dataset_caching=self.dc.dataset_caching,
        )
        self.val_loader = create_dataloader(
            os.path.join(self.dc.processed_dir, "valid.npy"),
            self.mc.block_size,
            self.tc.batch_size,
            shuffle=False,
            num_workers=self.tc.num_workers,
        )

        self.train_iter = iter(self.train_loader)
        self.step = 0
        self.best_val_loss = float("inf")

        # Resume from checkpoint if one exists
        self._resume_from_latest()

        # Wrap model in DDP after optimizer + resume (optimizer refs raw params)
        if self.is_distributed:
            self.model = wrap_model_ddp(self.model, self.rank)

        # TensorBoard (rank 0 only)
        self.writer = None
        if self.tc.tensorboard and is_main_rank(self.rank):
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.tc.log_dir)

        if is_main_rank(self.rank):
            os.makedirs(self.tc.log_dir, exist_ok=True)
            self.log_file = open(os.path.join(self.tc.log_dir, "training.log"), "a")
        else:
            self.log_file = None

    def _raw_model(self):
        """Get the unwrapped model (without DDP wrapper)."""
        return self.model.module if self.is_distributed else self.model

    def _get_device(self):
        if self.is_distributed:
            return torch.device("cpu")
        if self.tc.device == "mps" and torch.backends.mps.is_available():
            print("Using MPS (Apple GPU)")
            return torch.device("mps")
        print("Using CPU")
        return torch.device("cpu")

    def _create_optimizer(self):
        # Separate weight decay for different parameter groups
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() < 2 or "ln" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": self.tc.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        if self.tc.optimizer == "lion":
            from src.training.optimizers import Lion
            opt_class = Lion
        else:
            opt_class = torch.optim.AdamW

        if self.tc.cpu_offload:
            from src.training.optimizers import CPUOffloadOptimizer
            return CPUOffloadOptimizer(
                param_groups, opt_class,
                lr=self.tc.learning_rate, betas=(self.tc.beta1, self.tc.beta2),
            )

        return opt_class(
            param_groups, lr=self.tc.learning_rate,
            betas=(self.tc.beta1, self.tc.beta2),
        )

    def _find_latest_checkpoint(self):
        """Find the checkpoint with the highest step number."""
        ckpt_dir = self.tc.checkpoint_dir
        if not os.path.exists(ckpt_dir):
            return None
        files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
        if not files:
            return None
        latest = max(files, key=lambda f: int(f.split("_")[1]))
        return os.path.join(ckpt_dir, latest)

    def _resume_from_latest(self):
        """Resume training from the latest checkpoint if available."""
        ckpt_path = self._find_latest_checkpoint()
        if ckpt_path is None:
            return

        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.step = ckpt["step"]
        self.best_val_loss = ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf")))

        if self.ema and "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"])

        print(f"  Resumed at step {self.step}, val_loss {self.best_val_loss:.4f}")

    def _get_lr(self):
        """Cosine decay with linear warmup."""
        if self.step < self.tc.warmup_steps:
            return self.tc.learning_rate * self.step / self.tc.warmup_steps
        progress = (self.step - self.tc.warmup_steps) / max(1, self.tc.max_steps - self.tc.warmup_steps)
        return self.tc.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _get_batch(self):
        try:
            batch = next(self.train_iter)
        except StopIteration:
            self.train_iter = iter(self.train_loader)
            batch = next(self.train_iter)

        if self.dynamic_batching:
            x, y, mask = batch
            return x.to(self.device), y.to(self.device), mask.to(self.device)
        else:
            x, y = batch
            return x.to(self.device), y.to(self.device), None

    def _forward_backward(self, x, y, mask):
        """Run forward and backward pass, returning loss value."""
        if self.use_amp:
            with self.autocast_ctx:
                _, loss = self.model(x, y, loss_mask=mask)
            loss_scaled = loss / self.tc.grad_accum_steps
            self.scaler.scale(loss_scaled).backward()
        else:
            _, loss = self.model(x, y, loss_mask=mask)
            loss_scaled = loss / self.tc.grad_accum_steps
            loss_scaled.backward()
        return loss.item()

    def _apply_grad_noise(self):
        """Add gradient noise (Neelakantan et al., 2015) with annealed variance."""
        if self.tc.grad_noise <= 0:
            return
        stddev = self.tc.grad_noise / (1 + self.step) ** 0.55
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.add_(torch.randn_like(p.grad) * stddev)

    def _optimizer_step(self):
        """Clip gradients and step optimizer, handling mixed precision."""
        if self.use_amp and self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.grad_clip)
            self.optimizer.step()

    @torch.no_grad()
    def evaluate(self, max_batches=50):
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        count = 0
        for i, (x, y) in enumerate(self.val_loader):
            if i >= max_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            if self.use_amp:
                with self.autocast_ctx:
                    _, loss = self.model(x, y)
            else:
                _, loss = self.model(x, y)
            total_loss += loss.item()
            count += 1
        self.model.train()
        return total_loss / max(count, 1)

    def save_checkpoint(self, val_loss):
        """Save model checkpoint, keeping best 3. Only rank 0 saves."""
        if not is_main_rank(self.rank):
            return
        os.makedirs(self.tc.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.tc.checkpoint_dir, f"step_{self.step:06d}_loss_{val_loss:.4f}.pt")
        ckpt = {
            "step": self.step,
            "model_state_dict": self._raw_model().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
        }
        if self.ema:
            ckpt["ema_state_dict"] = self.ema.state_dict()
        torch.save(ckpt, path)
        print(f"  Checkpoint saved: {path}")

        # Keep only the 3 best checkpoints
        checkpoints = sorted(
            [f for f in os.listdir(self.tc.checkpoint_dir) if f.endswith(".pt")],
            key=lambda f: float(f.split("_loss_")[1].replace(".pt", "")),
        )
        for old in checkpoints[3:]:
            os.remove(os.path.join(self.tc.checkpoint_dir, old))

    def log(self, msg):
        if not is_main_rank(self.rank):
            return
        print(msg)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def _log_tensorboard(self, step, **kwargs):
        """Write scalars to TensorBoard if enabled."""
        if self.writer is None:
            return
        for key, value in kwargs.items():
            self.writer.add_scalar(key, value, step)

    def _log_gradient_histograms(self, step):
        """Write weight and gradient histograms to TensorBoard."""
        if self.writer is None:
            return
        for name, param in self.model.named_parameters():
            self.writer.add_histogram(f"weights/{name}", param, step)
            if param.grad is not None:
                self.writer.add_histogram(f"gradients/{name}", param.grad, step)

    def profile(self, num_steps=5):
        """Profile training for a few steps and print results."""
        from torch.profiler import profile as torch_profile, ProfilerActivity

        self.log(f"Profiling {num_steps} steps...")
        self.model.train()

        with torch_profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            for _ in range(num_steps):
                x, y, mask = self._get_batch()
                self.optimizer.zero_grad(set_to_none=True)
                if self.use_amp:
                    with self.autocast_ctx:
                        _, loss = self.model(x, y, loss_mask=mask)
                    loss.backward()
                else:
                    _, loss = self.model(x, y, loss_mask=mask)
                    loss.backward()
                self.optimizer.step()

        self.log(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
        trace_path = os.path.join(self.tc.log_dir, "trace.json")
        prof.export_chrome_trace(trace_path)
        self.log(f"Profile trace saved: {trace_path}")

    def train(self):
        """Main training loop with all experiment features."""
        params = self._raw_model().count_parameters()
        start_step = self.step
        self.log(f"Model parameters: {params:,}")
        if start_step > 0:
            self.log(f"Resuming from step {start_step}")
        self.log(f"Training for {self.tc.max_steps} steps (remaining: {self.tc.max_steps - start_step})")
        self.log(f"Device: {self.device}")

        # Log active experiments
        active = []
        if self.tc.optimizer != "adamw":
            active.append(f"optimizer={self.tc.optimizer}")
        if self.tc.label_smoothing > 0:
            active.append(f"label_smoothing={self.tc.label_smoothing}")
        if self.tc.grad_accum_steps > 1:
            active.append(f"grad_accum={self.tc.grad_accum_steps}")
        if self.tc.grad_noise > 0:
            active.append(f"grad_noise={self.tc.grad_noise}")
        if self.tc.ema:
            active.append(f"ema(decay={self.tc.ema_decay})")
        if self.tc.grad_checkpoint:
            active.append("grad_checkpoint")
        if self.use_amp:
            active.append(f"mixed_precision={self.tc.mixed_precision}")
        if self.tc.cpu_offload:
            active.append("cpu_offload")
        if self.dc.dynamic_batching:
            active.append("dynamic_batching")
        if self.dc.dataset_caching:
            active.append("dataset_caching")
        if self.tc.tensorboard:
            active.append("tensorboard")
        if active:
            self.log(f"Experiments: {', '.join(active)}")

        self.log("-" * 60)

        if start_step >= self.tc.max_steps:
            self.log("Training already complete. Nothing to do.")
            return

        self.model.train()
        t0 = time.time()
        running_loss = 0.0

        for self.step in range(start_step + 1, self.tc.max_steps + 1):
            # Update learning rate
            lr = self._get_lr()
            self._set_lr(lr)

            # Forward + backward with gradient accumulation
            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for micro_step in range(self.tc.grad_accum_steps):
                x, y, mask = self._get_batch()
                step_loss += self._forward_backward(x, y, mask)

            step_loss /= self.tc.grad_accum_steps  # average loss across micro-batches

            # Gradient noise
            self._apply_grad_noise()

            # Optimizer step (handles mixed precision, clipping)
            self._optimizer_step()

            # EMA update
            if self.ema:
                self.ema.update()

            running_loss += step_loss

            # Log training metrics
            if self.step % self.tc.log_interval == 0:
                avg_loss = running_loss / self.tc.log_interval
                elapsed = time.time() - t0
                steps_per_sec = (self.step - start_step) / elapsed
                eta_min = (self.tc.max_steps - self.step) / max(steps_per_sec, 0.01) / 60
                self.log(
                    f"Step {self.step:6d}/{self.tc.max_steps} | "
                    f"loss {avg_loss:.4f} | ppl {math.exp(min(avg_loss, 20)):.1f} | "
                    f"lr {lr:.2e} | {steps_per_sec:.1f} steps/s | "
                    f"ETA {eta_min:.0f}min"
                )
                self._log_tensorboard(
                    self.step,
                    **{"train/loss": avg_loss, "train/perplexity": math.exp(min(avg_loss, 20)),
                       "train/lr": lr},
                )
                running_loss = 0.0

            # Evaluate
            if self.step % self.tc.eval_interval == 0:
                if self.ema:
                    self.ema.apply_shadow()
                val_loss = self.evaluate()
                if self.ema:
                    self.ema.restore()

                self.log(
                    f"  >>> Validation loss: {val_loss:.4f} | ppl: {math.exp(min(val_loss, 20)):.1f}"
                )
                self._log_tensorboard(
                    self.step,
                    **{"val/loss": val_loss, "val/perplexity": math.exp(min(val_loss, 20))},
                )

                # Gradient histograms at eval time
                self._log_gradient_histograms(self.step)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.log(f"  >>> New best validation loss!")

            # Save checkpoint
            if self.step % self.tc.save_interval == 0:
                if self.ema:
                    self.ema.apply_shadow()
                val_loss = self.evaluate()
                if self.ema:
                    self.ema.restore()
                self.save_checkpoint(val_loss)

        # Final evaluation and save
        if self.ema:
            self.ema.apply_shadow()
        val_loss = self.evaluate()
        if self.ema:
            self.ema.restore()
        self.save_checkpoint(val_loss)

        elapsed = time.time() - t0
        self.log("-" * 60)
        self.log(f"Training complete in {elapsed / 60:.1f} minutes")
        self.log(f"Best validation loss: {self.best_val_loss:.4f} (ppl: {math.exp(min(self.best_val_loss, 20)):.1f})")

        if self.writer:
            self.writer.close()
        if is_main_rank(self.rank):
            self.log_file.close()
        cleanup_distributed()
