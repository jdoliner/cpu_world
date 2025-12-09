#!/usr/bin/env python3
"""
Phase 2/3: Policy Training

Train the Policy model to generate code that reaches target states.
Uses the frozen World Model for "mental replay" / imagination.
"""

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.loader import SyncTraceGenerator
from src.data.curiosity import collate_transitions, Transition
from src.env.riscv_env import EnvConfig, RISCVEnv, Action
from src.model.world_model import WorldModel, WorldModelConfig
from src.model.policy import PolicyTransformer, PolicyConfig, GradientMethod
from src.model.encoder import EncoderConfig


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PolicyTrainingConfig:
    """Configuration for policy training."""
    # Training
    num_steps: int = 50000
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    
    # Policy model
    d_model: int = 1024
    d_hidden: int = 2048
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    
    # Training mode
    gradient_method: str = "hybrid"  # "gumbel", "reinforce", "hybrid"
    gumbel_temperature: float = 1.0
    gumbel_anneal_rate: float = 0.9999
    min_gumbel_temperature: float = 0.5
    
    # Sequence generation
    max_sequence_length: int = 10
    
    # World model
    world_model_path: str = "outputs/world_model/checkpoint_final.pt"
    
    # Reward shaping
    use_world_model_reward: bool = True  # Use World Model for dense rewards
    final_state_weight: float = 1.0
    intermediate_reward_weight: float = 0.1
    
    # Logging
    log_interval: int = 100
    eval_interval: int = 1000
    save_interval: int = 5000
    
    # Paths
    output_dir: str = "outputs/policy"
    checkpoint_path: Optional[str] = None
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16: bool = True


def load_world_model(path: str, device: str) -> WorldModel:
    """Load a trained World Model."""
    checkpoint = torch.load(path, map_location=device)
    
    # Extract config if available
    if "config" in checkpoint and hasattr(checkpoint["config"], "d_model"):
        model_config = WorldModelConfig(
            d_model=checkpoint["config"].d_model,
            d_hidden=checkpoint["config"].d_hidden,
            num_layers=checkpoint["config"].num_layers,
        )
    else:
        model_config = WorldModelConfig()
    
    model = WorldModel(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # Freeze world model
    for param in model.parameters():
        param.requires_grad = False
    
    logger.info(f"Loaded World Model from {path}")
    return model


def generate_goal_pairs(
    env: RISCVEnv,
    num_pairs: int,
    trace_length: int = 5,
    seed: Optional[int] = None,
) -> List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], List[Action]]]:
    """
    Generate (start_state, goal_state, action_sequence) triplets.
    
    This is for supervised training: we execute random sequences
    and record the start/end states and actions.
    
    Args:
        env: Environment instance
        num_pairs: Number of pairs to generate
        trace_length: Length of action sequences
        seed: Random seed
        
    Returns:
        List of (start_state, goal_state, actions) tuples
    """
    from src.data.curiosity import RandomPolicy
    
    rng = np.random.default_rng(seed)
    policy = RandomPolicy(seed=seed)
    pairs = []
    
    for _ in range(num_pairs):
        # Reset and record start state
        obs = env.reset()
        start_state = obs.to_dict()
        
        # Execute random actions
        actions = []
        for _ in range(trace_length):
            action = policy.sample_action(obs)
            result = env.step(action)
            actions.append(action)
            obs = result.observation
            
            if result.done or result.truncated:
                break
        
        # Record goal state
        goal_state = obs.to_dict()
        
        # Convert states to tensors
        start_tensors = {k: torch.from_numpy(v).unsqueeze(0) for k, v in start_state.items()}
        goal_tensors = {k: torch.from_numpy(v).unsqueeze(0) for k, v in goal_state.items()}
        
        pairs.append((start_tensors, goal_tensors, actions))
    
    return pairs


def compute_imagination_reward(
    world_model: WorldModel,
    policy: PolicyTransformer,
    start_state: Dict[str, torch.Tensor],
    goal_state: Dict[str, torch.Tensor],
    num_steps: int,
    config: PolicyTrainingConfig,
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """
    Compute reward by "imagining" trajectory through World Model.
    
    Args:
        world_model: Frozen World Model
        policy: Policy model
        start_state: Starting state
        goal_state: Target state
        num_steps: Number of imagination steps
        config: Training config
        
    Returns:
        Tuple of (total_reward, trajectory of states)
    """
    device = next(world_model.parameters()).device
    
    # Encode context
    context = policy.encode_context(start_state, goal_state)
    
    # Current imagined state
    current_state = {k: v.clone() for k, v in start_state.items()}
    trajectory = [current_state]
    
    total_reward = torch.tensor(0.0, device=device)
    action_history = None
    
    for step in range(num_steps):
        # Generate action
        logits = policy.forward(context, action_history)
        
        # Sample using Gumbel-softmax for differentiability
        if config.gradient_method in ("gumbel", "hybrid"):
            samples = policy.sample_action_gumbel(
                {k: v[:, -1:] for k, v in logits.items()},
                temperature=config.gumbel_temperature,
            )
            
            # Convert one-hot to indices for World Model
            opcode_idx = samples["opcode"].argmax(dim=-1)
            rd_idx = samples["rd"].argmax(dim=-1)
            rs1_idx = samples["rs1"].argmax(dim=-1)
            rs2_idx = samples["rs2"].argmax(dim=-1)
            imm = (samples["imm"] * (config.d_model // 2)).squeeze(-1).long()
            
            action_tokens = torch.stack([opcode_idx, rd_idx, rs1_idx, imm], dim=-1)
            action_tokens = action_tokens.view(-1, 1, 4)
        else:
            action_tokens, _ = policy.sample_action(
                {k: v[:, -1:] for k, v in logits.items()},
                deterministic=False,
            )
        
        # Predict next state with World Model
        with torch.no_grad():
            wm_output = world_model(
                registers=current_state["registers"],
                pc_window=current_state["pc_window"],
                sp_window=current_state["sp_window"],
                pointer_windows=current_state["pointer_windows"],
                action_tokens=action_tokens.squeeze(1),
            )
        
        # Get predicted next state
        next_registers = world_model.predict_registers(wm_output)
        
        # Update current state (simplified - just registers)
        current_state = {
            "registers": next_registers,
            "pc": current_state["pc"],  # Would need PC prediction too
            "pc_window": current_state["pc_window"],
            "sp_window": current_state["sp_window"],
            "pointer_windows": current_state["pointer_windows"],
        }
        trajectory.append(current_state)
        
        # Update action history
        if action_history is None:
            action_history = action_tokens
        else:
            action_history = torch.cat([action_history, action_tokens], dim=1)
        
        # Intermediate reward: negative distance to goal
        if config.use_world_model_reward:
            reg_diff = (current_state["registers"].float() - goal_state["registers"].float()).abs().mean()
            total_reward = total_reward - config.intermediate_reward_weight * reg_diff
    
    # Final reward: how close to goal?
    final_reg_diff = (current_state["registers"].float() - goal_state["registers"].float()).abs().mean()
    total_reward = total_reward - config.final_state_weight * final_reg_diff
    
    return total_reward, trajectory


def train_step_supervised(
    policy: PolicyTransformer,
    start_state: Dict[str, torch.Tensor],
    goal_state: Dict[str, torch.Tensor],
    target_actions: List[Action],
    optimizer: torch.optim.Optimizer,
    config: PolicyTrainingConfig,
) -> Dict[str, float]:
    """Supervised training step (Phase 2)."""
    policy.train()
    optimizer.zero_grad()
    
    # Convert actions to tensor
    action_tokens = torch.stack([
        torch.tensor(a.to_tokens(), dtype=torch.long)
        for a in target_actions
    ]).unsqueeze(0)  # [1, seq_len, 4]
    
    device = next(policy.parameters()).device
    action_tokens = action_tokens.to(device)
    
    # Encode context
    context = policy.encode_context(start_state, goal_state)
    
    # Compute loss
    if config.use_bf16 and "cuda" in config.device:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = policy.compute_loss_supervised(context, action_tokens)
    else:
        losses = policy.compute_loss_supervised(context, action_tokens)
    
    # Backward
    losses["total_loss"].backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
    optimizer.step()
    
    return {k: v.item() for k, v in losses.items()}


def train_step_imagination(
    policy: PolicyTransformer,
    world_model: WorldModel,
    start_state: Dict[str, torch.Tensor],
    goal_state: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: PolicyTrainingConfig,
) -> Dict[str, float]:
    """
    Training step using World Model imagination (Phase 3).
    
    Generate actions, run through World Model, compute reward,
    backprop through the whole thing.
    """
    policy.train()
    optimizer.zero_grad()
    
    # Compute reward through imagination
    reward, trajectory = compute_imagination_reward(
        world_model,
        policy,
        start_state,
        goal_state,
        num_steps=config.max_sequence_length,
        config=config,
    )
    
    # Loss is negative reward (we want to maximize reward)
    loss = -reward
    
    # Backward
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
    optimizer.step()
    
    return {
        "imagination_loss": loss.item(),
        "reward": reward.item(),
    }


def evaluate_policy(
    policy: PolicyTransformer,
    env: RISCVEnv,
    num_episodes: int = 10,
    max_steps: int = 10,
) -> Dict[str, float]:
    """
    Evaluate policy on real environment.
    
    Generate actions from policy and execute in real env.
    """
    policy.eval()
    device = next(policy.parameters()).device
    
    total_success = 0
    total_steps = 0
    
    with torch.no_grad():
        for _ in range(num_episodes):
            obs = env.reset()
            start_state = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.to_dict().items()}
            
            # For evaluation, we don't have a specific goal
            # Just check if policy generates valid, executable instructions
            for step in range(max_steps):
                # Generate action
                actions = policy.generate(
                    start_state,
                    goal_state=None,
                    max_length=1,
                    deterministic=True,
                )
                
                if not actions:
                    break
                
                action = actions[0]
                result = env.step(action)
                
                if result.info.get("error") is None:
                    total_success += 1
                total_steps += 1
                
                # Update state
                obs = result.observation
                start_state = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.to_dict().items()}
                
                if result.done or result.truncated:
                    break
    
    return {
        "success_rate": total_success / max(total_steps, 1),
        "avg_steps": total_steps / num_episodes,
    }


def main(config: PolicyTrainingConfig):
    """Main training loop."""
    # Setup output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup tensorboard
    writer = SummaryWriter(log_dir=output_dir / "tensorboard")
    
    # Setup device
    device = torch.device(config.device)
    logger.info(f"Using device: {device}")
    
    # Load World Model
    world_model = load_world_model(config.world_model_path, config.device)
    
    # Create Policy model
    policy_config = PolicyConfig(
        d_model=config.d_model,
        d_hidden=config.d_hidden,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        dropout=config.dropout,
        gradient_method=GradientMethod(config.gradient_method),
        gumbel_temperature=config.gumbel_temperature,
    )
    policy = PolicyTransformer(policy_config)
    policy = policy.to(device)
    
    logger.info(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    # Create scheduler
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        return 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Create environment for data generation and evaluation
    env = RISCVEnv(EnvConfig(max_steps=100))
    
    # Training loop
    logger.info(f"Starting training")
    pbar = tqdm(range(config.num_steps), desc="Training")
    
    gumbel_temp = config.gumbel_temperature
    
    for step in pbar:
        # Generate training pair
        pairs = generate_goal_pairs(env, num_pairs=1, trace_length=config.max_sequence_length)
        start_state, goal_state, target_actions = pairs[0]
        
        # Move to device
        start_state = {k: v.to(device) for k, v in start_state.items()}
        goal_state = {k: v.to(device) for k, v in goal_state.items()}
        
        # Training step based on method
        if config.gradient_method == "hybrid":
            # Alternate between supervised and imagination
            if step % 2 == 0:
                losses = train_step_supervised(
                    policy, start_state, goal_state, target_actions,
                    optimizer, config,
                )
            else:
                losses = train_step_imagination(
                    policy, world_model, start_state, goal_state,
                    optimizer, config,
                )
        elif config.gradient_method == "gumbel":
            losses = train_step_imagination(
                policy, world_model, start_state, goal_state,
                optimizer, config,
            )
        else:  # reinforce - not fully implemented
            losses = train_step_supervised(
                policy, start_state, goal_state, target_actions,
                optimizer, config,
            )
        
        scheduler.step()
        
        # Anneal Gumbel temperature
        gumbel_temp = max(
            config.min_gumbel_temperature,
            gumbel_temp * config.gumbel_anneal_rate,
        )
        config.gumbel_temperature = gumbel_temp
        
        # Logging
        if step % config.log_interval == 0:
            for k, v in losses.items():
                writer.add_scalar(f"train/{k}", v, step)
            writer.add_scalar("train/gumbel_temperature", gumbel_temp, step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
            
            pbar.set_postfix(losses)
        
        # Evaluation
        if step % config.eval_interval == 0 and step > 0:
            eval_results = evaluate_policy(policy, env)
            
            for k, v in eval_results.items():
                writer.add_scalar(f"eval/{k}", v, step)
            
            logger.info(
                f"Step {step}: "
                f"success_rate={eval_results['success_rate']:.4f}"
            )
        
        # Save checkpoint
        if step % config.save_interval == 0 and step > 0:
            checkpoint = {
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "step": step,
                "config": config,
            }
            torch.save(checkpoint, output_dir / f"checkpoint_{step}.pt")
            logger.info(f"Saved checkpoint at step {step}")
    
    # Final save
    checkpoint = {
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": config.num_steps,
        "config": config,
    }
    torch.save(checkpoint, output_dir / "checkpoint_final.pt")
    
    env.close()
    writer.close()
    
    logger.info("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Policy Model")
    parser.add_argument("--num-steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--world-model-path", type=str, required=True)
    parser.add_argument("--gradient-method", type=str, default="hybrid",
                        choices=["gumbel", "reinforce", "hybrid"])
    parser.add_argument("--output-dir", type=str, default="outputs/policy")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-bf16", action="store_true")
    
    args = parser.parse_args()
    
    config = PolicyTrainingConfig(
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        d_model=args.d_model,
        num_layers=args.num_layers,
        world_model_path=args.world_model_path,
        gradient_method=args.gradient_method,
        output_dir=args.output_dir,
        device=args.device,
        use_bf16=not args.no_bf16,
    )
    
    main(config)
