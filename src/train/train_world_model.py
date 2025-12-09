#!/usr/bin/env python3
"""
Phase 1: World Model Training

Train the World Model to predict CPU state transitions.
Goal: Learn the "physics" of RISC-V execution.
"""

import argparse
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.loader import TraceConfig, SyncTraceGenerator, create_dataloader
from src.data.curiosity import collate_transitions
from src.env.riscv_env import EnvConfig
from src.model.world_model import WorldModel, WorldModelConfig, create_world_model
from src.model.encoder import EncoderConfig


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Training
    num_steps: int = 100000
    batch_size: int = 256
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    
    # Model
    d_model: int = 1024
    d_hidden: int = 2048
    num_layers: int = 4
    dropout: float = 0.1
    predict_memory: bool = True
    
    # Data generation
    num_workers: int = 4
    episode_length: int = 100
    
    # Logging
    log_interval: int = 100
    eval_interval: int = 1000
    save_interval: int = 5000
    
    # Paths
    output_dir: str = "outputs/world_model"
    checkpoint_path: Optional[str] = None
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16: bool = True
    compile_model: bool = True


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Create optimizer with weight decay."""
    # Separate parameters that should and shouldn't have weight decay
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "embedding" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=config.learning_rate)
    
    return optimizer


def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig):
    """Create learning rate scheduler with warmup."""
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        return 1.0
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def batch_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    """Move batch to device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def train_step(
    model: WorldModel,
    batch: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    config: TrainingConfig,
) -> Dict[str, float]:
    """Perform one training step."""
    model.train()
    optimizer.zero_grad()
    
    # Forward pass with optional mixed precision
    if config.use_bf16 and config.device == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = model.compute_loss_batch(batch)
    else:
        losses = model.compute_loss_batch(batch)
    
    loss = losses["total_loss"]
    
    # Backward pass
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
    
    return {k: v.item() for k, v in losses.items()}


def evaluate(
    model: WorldModel,
    generator: SyncTraceGenerator,
    num_batches: int = 10,
    batch_size: int = 64,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate model on random traces."""
    model.eval()
    
    total_losses = {}
    total_accuracy = {}
    
    with torch.no_grad():
        for _ in range(num_batches):
            # Generate batch
            transitions = generator.generate_batch(batch_size)
            batch_dict = collate_transitions(transitions)
            
            # Convert to tensors
            batch = {k: torch.from_numpy(v).to(device) for k, v in batch_dict.items()}
            
            # Forward pass
            predictions = model.forward_batch(batch)
            
            targets = {
                "registers": batch["state_after_registers"],
                "pc": batch["state_after_pc"],
                "pc_window": batch["state_after_pc_window"],
                "sp_window": batch["state_after_sp_window"],
                "pointer_windows": batch["state_after_pointer_windows"],
            }
            
            # Compute losses
            losses = model.compute_loss(predictions, targets)
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            
            # Compute accuracy
            accuracy = model.compute_accuracy(predictions, targets)
            for k, v in accuracy.items():
                total_accuracy[k] = total_accuracy.get(k, 0) + v
    
    # Average
    num_samples = num_batches
    avg_losses = {k: v / num_samples for k, v in total_losses.items()}
    avg_accuracy = {k: v / num_samples for k, v in total_accuracy.items()}
    
    return {**avg_losses, **avg_accuracy}


def save_checkpoint(
    model: WorldModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    config: TrainingConfig,
    path: str,
):
    """Save training checkpoint."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "config": config,
    }
    torch.save(checkpoint, path)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: str,
    model: WorldModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler = None,
) -> int:
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    logger.info(f"Loaded checkpoint from {path}")
    return checkpoint["step"]


def main(config: TrainingConfig):
    """Main training loop."""
    # Setup output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup tensorboard
    writer = SummaryWriter(log_dir=output_dir / "tensorboard")
    
    # Setup device
    device = torch.device(config.device)
    logger.info(f"Using device: {device}")
    
    # Create model
    model_config = WorldModelConfig(
        d_model=config.d_model,
        d_hidden=config.d_hidden,
        num_layers=config.num_layers,
        dropout=config.dropout,
        predict_memory=config.predict_memory,
    )
    model = create_world_model(model_config)
    model = model.to(device)
    
    # Optionally compile model
    if config.compile_model and hasattr(torch, "compile"):
        logger.info("Compiling model with torch.compile...")
        model = torch.compile(model)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    
    # Create gradient scaler for mixed precision (not needed for bf16)
    scaler = None  # bf16 doesn't need a scaler
    
    # Load checkpoint if specified
    start_step = 0
    if config.checkpoint_path:
        start_step = load_checkpoint(config.checkpoint_path, model, optimizer, scheduler)
    
    # Create data generator for training
    # Using synchronous generator for simplicity; switch to parallel for production
    train_generator = SyncTraceGenerator(
        env_config=EnvConfig(max_steps=config.episode_length),
        seed=42,
    )
    
    # Create separate generator for evaluation
    eval_generator = SyncTraceGenerator(
        env_config=EnvConfig(max_steps=config.episode_length),
        seed=123,
    )
    
    # Training loop
    logger.info(f"Starting training from step {start_step}")
    pbar = tqdm(range(start_step, config.num_steps), desc="Training")
    
    losses_history = []
    
    for step in pbar:
        # Generate batch
        transitions = train_generator.generate_batch(config.batch_size)
        batch_dict = collate_transitions(transitions)
        
        # Convert to tensors and move to device
        batch = {k: torch.from_numpy(v).to(device) for k, v in batch_dict.items()}
        
        # Training step
        losses = train_step(model, batch, optimizer, scaler, config)
        scheduler.step()
        
        losses_history.append(losses)
        
        # Logging
        if step % config.log_interval == 0:
            # Average recent losses
            avg_losses = {
                k: np.mean([l[k] for l in losses_history[-config.log_interval:]])
                for k in losses
            }
            
            # Log to tensorboard
            for k, v in avg_losses.items():
                writer.add_scalar(f"train/{k}", v, step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{avg_losses['total_loss']:.4f}",
                "reg": f"{avg_losses['register_loss']:.4f}",
            })
        
        # Evaluation
        if step % config.eval_interval == 0 and step > 0:
            eval_results = evaluate(model, eval_generator, device=config.device)
            
            for k, v in eval_results.items():
                writer.add_scalar(f"eval/{k}", v, step)
            
            logger.info(
                f"Step {step}: "
                f"eval_loss={eval_results['total_loss']:.4f}, "
                f"reg_acc={eval_results['register_accuracy']:.4f}, "
                f"byte_acc={eval_results['register_byte_accuracy']:.4f}"
            )
        
        # Save checkpoint
        if step % config.save_interval == 0 and step > 0:
            save_checkpoint(
                model, optimizer, scheduler, step, config,
                str(output_dir / f"checkpoint_{step}.pt")
            )
    
    # Final save
    save_checkpoint(
        model, optimizer, scheduler, config.num_steps, config,
        str(output_dir / "checkpoint_final.pt")
    )
    
    # Cleanup
    train_generator.close()
    eval_generator.close()
    writer.close()
    
    logger.info("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train World Model")
    parser.add_argument("--num-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="outputs/world_model")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    
    args = parser.parse_args()
    
    config = TrainingConfig(
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_bf16=not args.no_bf16,
        compile_model=not args.no_compile,
    )
    
    main(config)
