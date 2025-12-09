"""
Curiosity-driven exploration for RISC-V environment.

This module implements:
- SimpleMLPPolicy: A lightweight MLP that generates actions based on current state
- PriorityMap: Tracks which instruction types have high prediction error
- CuriosityAgent: Combines policy with priority-weighted action sampling
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.env.riscv_env import (
    Opcode,
    NUM_OPCODES,
    NUM_REGISTERS,
    IMM_MIN,
    IMM_MAX,
    MEMORY_WINDOW_SIZE,
    NUM_POINTER_REGS,
    Action,
    Observation,
)


@dataclass
class PriorityMapConfig:
    """Configuration for the Priority Map."""
    num_opcodes: int = NUM_OPCODES
    num_context_buckets: int = 8  # Discretize state features into buckets
    smoothing: float = 0.1  # Smoothing for priority updates
    min_priority: float = 0.01  # Minimum priority to ensure exploration
    temperature: float = 1.0  # Temperature for softmax sampling


class PriorityMap:
    """
    Tracks instruction priorities based on World Model prediction errors.
    
    The GPU training process computes prediction errors and updates this map.
    Workers use the map to sample "interesting" instructions.
    """
    
    def __init__(self, config: Optional[PriorityMapConfig] = None):
        self.config = config or PriorityMapConfig()
        
        # Priority table: [opcode] -> priority score (higher = more interesting)
        # Start with uniform priorities
        self.priorities = np.ones(self.config.num_opcodes, dtype=np.float32)
        
        # Running statistics for each opcode
        self.error_sum = np.zeros(self.config.num_opcodes, dtype=np.float64)
        self.count = np.zeros(self.config.num_opcodes, dtype=np.int64)
        
        # Optional: context-aware priorities
        # Shape: [num_opcodes, num_context_buckets]
        self.context_priorities = np.ones(
            (self.config.num_opcodes, self.config.num_context_buckets),
            dtype=np.float32
        )
    
    def update(self, opcode: int, error: float, context_bucket: int = 0) -> None:
        """
        Update priority for an instruction type based on prediction error.
        
        Args:
            opcode: The instruction opcode
            error: The World Model's prediction error for this instruction
            context_bucket: Optional context bucket for more fine-grained priorities
        """
        if opcode < 0 or opcode >= self.config.num_opcodes:
            return
        
        self.error_sum[opcode] += error
        self.count[opcode] += 1
        
        # Update priority using exponential moving average
        if self.count[opcode] > 0:
            avg_error = self.error_sum[opcode] / self.count[opcode]
            self.priorities[opcode] = (
                self.config.smoothing * avg_error + 
                (1 - self.config.smoothing) * self.priorities[opcode]
            )
        
        # Ensure minimum priority
        self.priorities[opcode] = max(self.priorities[opcode], self.config.min_priority)
    
    def batch_update(self, opcodes: np.ndarray, errors: np.ndarray) -> None:
        """
        Batch update priorities from GPU training.
        
        Args:
            opcodes: Array of instruction opcodes
            errors: Array of corresponding prediction errors
        """
        for opcode, error in zip(opcodes, errors):
            self.update(int(opcode), float(error))
    
    def get_sampling_probs(self, context_bucket: int = 0) -> np.ndarray:
        """
        Get sampling probabilities for each opcode.
        
        Returns:
            Array of probabilities (sums to 1)
        """
        # Apply temperature-scaled softmax
        logits = self.priorities / self.config.temperature
        exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
        probs = exp_logits / exp_logits.sum()
        return probs
    
    def sample_opcode(self, rng: np.random.Generator, context_bucket: int = 0) -> int:
        """
        Sample an opcode based on current priorities.
        
        Args:
            rng: Random number generator
            context_bucket: Optional context for sampling
            
        Returns:
            Sampled opcode index
        """
        probs = self.get_sampling_probs(context_bucket)
        return int(rng.choice(self.config.num_opcodes, p=probs))
    
    def to_dict(self) -> Dict[str, np.ndarray]:
        """Serialize to dictionary for multiprocessing."""
        return {
            "priorities": self.priorities.copy(),
            "error_sum": self.error_sum.copy(),
            "count": self.count.copy(),
        }
    
    def from_dict(self, data: Dict[str, np.ndarray]) -> None:
        """Load from dictionary."""
        self.priorities = data["priorities"].copy()
        self.error_sum = data["error_sum"].copy()
        self.count = data["count"].copy()
    
    def reset_statistics(self) -> None:
        """Reset running statistics but keep priorities."""
        self.error_sum.fill(0)
        self.count.fill(0)


@dataclass
class MLPPolicyConfig:
    """Configuration for the MLP policy."""
    hidden_dim: int = 256
    num_layers: int = 3
    dropout: float = 0.1
    # Input dimensions
    num_registers: int = NUM_REGISTERS
    memory_window_size: int = MEMORY_WINDOW_SIZE
    num_pointer_windows: int = NUM_POINTER_REGS
    # Output dimensions
    num_opcodes: int = NUM_OPCODES
    num_register_choices: int = NUM_REGISTERS
    imm_range: Tuple[int, int] = (IMM_MIN, IMM_MAX)


class SimpleMLPPolicy(nn.Module):
    """
    Lightweight MLP policy for generating actions.
    
    This runs on CPU in worker processes and should be fast.
    It samples actions based on current state and priority map.
    """
    
    def __init__(self, config: Optional[MLPPolicyConfig] = None):
        super().__init__()
        self.config = config or MLPPolicyConfig()
        
        # Calculate input dimension
        # Registers: 32 values
        # Memory windows: PC (64) + SP (64) + 3 pointer windows (3*64)
        self.input_dim = (
            self.config.num_registers +  # 32 registers
            self.config.memory_window_size +  # PC window
            self.config.memory_window_size +  # SP window
            self.config.num_pointer_windows * self.config.memory_window_size  # pointer windows
        )
        
        # Build MLP layers
        layers = []
        in_dim = self.input_dim
        for i in range(self.config.num_layers - 1):
            layers.append(nn.Linear(in_dim, self.config.hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.config.dropout))
            in_dim = self.config.hidden_dim
        
        self.backbone = nn.Sequential(*layers)
        
        # Output heads
        # 1. Opcode head: predicts logits for each opcode
        self.opcode_head = nn.Linear(self.config.hidden_dim, self.config.num_opcodes)
        
        # 2. Register heads: predict rd, rs1
        self.rd_head = nn.Linear(self.config.hidden_dim, self.config.num_register_choices)
        self.rs1_head = nn.Linear(self.config.hidden_dim, self.config.num_register_choices)
        
        # 3. rs2/immediate head: predict rs2 (for R-type) and immediate (for I-type)
        self.rs2_head = nn.Linear(self.config.hidden_dim, self.config.num_register_choices)
        # Immediate as continuous value (will be discretized)
        self.imm_head = nn.Linear(self.config.hidden_dim, 1)
    
    def _preprocess_observation(self, obs: Observation) -> Tensor:
        """Convert observation to tensor."""
        # Normalize registers to [-1, 1] range (divide by max int32)
        registers = obs.registers.astype(np.float32) / (2**31)
        
        # Normalize memory windows to [0, 1]
        pc_window = obs.pc_window.astype(np.float32) / 255.0
        sp_window = obs.sp_window.astype(np.float32) / 255.0
        pointer_windows = obs.pointer_windows.astype(np.float32).flatten() / 255.0
        
        # Concatenate all features
        features = np.concatenate([registers, pc_window, sp_window, pointer_windows])
        return torch.from_numpy(features).unsqueeze(0)  # Add batch dimension
    
    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, input_dim]
            
        Returns:
            Dictionary of output tensors
        """
        features = self.backbone(x)
        
        return {
            "opcode_logits": self.opcode_head(features),
            "rd_logits": self.rd_head(features),
            "rs1_logits": self.rs1_head(features),
            "rs2_logits": self.rs2_head(features),
            "imm": torch.tanh(self.imm_head(features)),  # Normalized to [-1, 1]
        }
    
    @torch.no_grad()
    def sample_action(
        self,
        obs: Observation,
        priority_map: Optional[PriorityMap] = None,
        rng: Optional[np.random.Generator] = None,
        temperature: float = 1.0,
    ) -> Action:
        """
        Sample an action from the policy.
        
        Args:
            obs: Current observation
            priority_map: Optional priority map for weighted sampling
            rng: Random number generator
            temperature: Sampling temperature (higher = more random)
            
        Returns:
            Sampled action
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Preprocess observation
        x = self._preprocess_observation(obs)
        
        # Forward pass
        outputs = self.forward(x)
        
        # Sample opcode
        if priority_map is not None:
            # Use priority map to weight opcode sampling
            priority_probs = priority_map.get_sampling_probs()
            policy_logits = outputs["opcode_logits"].squeeze().numpy()
            policy_probs = F.softmax(torch.tensor(policy_logits) / temperature, dim=0).numpy()
            
            # Combine priority and policy probabilities
            combined_probs = priority_probs * policy_probs
            combined_probs = combined_probs / combined_probs.sum()
            opcode = int(rng.choice(NUM_OPCODES, p=combined_probs))
        else:
            opcode_logits = outputs["opcode_logits"].squeeze() / temperature
            opcode_probs = F.softmax(opcode_logits, dim=0).numpy()
            opcode = int(rng.choice(NUM_OPCODES, p=opcode_probs))
        
        # Sample registers
        rd_logits = outputs["rd_logits"].squeeze() / temperature
        rd_probs = F.softmax(rd_logits, dim=0).numpy()
        rd = int(rng.choice(NUM_REGISTERS, p=rd_probs))
        
        rs1_logits = outputs["rs1_logits"].squeeze() / temperature
        rs1_probs = F.softmax(rs1_logits, dim=0).numpy()
        rs1 = int(rng.choice(NUM_REGISTERS, p=rs1_probs))
        
        # Sample rs2 or immediate based on opcode type
        op = Opcode(opcode)
        if op in (Opcode.ADD, Opcode.SUB, Opcode.AND, Opcode.OR, Opcode.XOR,
                  Opcode.SLL, Opcode.SRL, Opcode.SRA, Opcode.SLT, Opcode.SLTU):
            # R-type: use rs2
            rs2_logits = outputs["rs2_logits"].squeeze() / temperature
            rs2_probs = F.softmax(rs2_logits, dim=0).numpy()
            rs2_or_imm = int(rng.choice(NUM_REGISTERS, p=rs2_probs))
        else:
            # I-type or other: use immediate
            imm_normalized = outputs["imm"].item()
            imm_range = IMM_MAX - IMM_MIN
            rs2_or_imm = int(imm_normalized * imm_range / 2)  # Scale to immediate range
        
        return Action(opcode=opcode, rd=rd, rs1=rs1, rs2_or_imm=rs2_or_imm)


class RandomPolicy:
    """
    Simple random policy for bootstrapping.
    
    Generates uniformly random valid instructions.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
    
    def sample_action(
        self,
        obs: Optional[Observation] = None,
        priority_map: Optional[PriorityMap] = None,
    ) -> Action:
        """
        Sample a random action.
        
        Args:
            obs: Ignored (random policy doesn't use state)
            priority_map: Optional priority map for weighted opcode sampling
            
        Returns:
            Random action
        """
        # Sample opcode
        if priority_map is not None:
            opcode = priority_map.sample_opcode(self.rng)
        else:
            opcode = int(self.rng.integers(0, NUM_OPCODES))
        
        # Sample registers
        rd = int(self.rng.integers(0, NUM_REGISTERS))
        rs1 = int(self.rng.integers(0, NUM_REGISTERS))
        
        # Sample rs2 or immediate based on opcode type
        op = Opcode(opcode)
        if op in (Opcode.ADD, Opcode.SUB, Opcode.AND, Opcode.OR, Opcode.XOR,
                  Opcode.SLL, Opcode.SRL, Opcode.SRA, Opcode.SLT, Opcode.SLTU):
            # R-type: use rs2
            rs2_or_imm = int(self.rng.integers(0, NUM_REGISTERS))
        else:
            # I-type or other: use immediate
            rs2_or_imm = int(self.rng.integers(IMM_MIN, IMM_MAX + 1))
        
        return Action(opcode=opcode, rd=rd, rs1=rs1, rs2_or_imm=rs2_or_imm)


@dataclass
class Transition:
    """A single state transition from the environment."""
    state_before: Observation
    action: Action
    state_after: Observation
    reward: float
    done: bool
    info: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, np.ndarray]:
        """Convert to dictionary of numpy arrays for batching."""
        return {
            "state_before_registers": self.state_before.registers,
            "state_before_pc": np.array([self.state_before.pc], dtype=np.int64),
            "state_before_pc_window": self.state_before.pc_window,
            "state_before_sp_window": self.state_before.sp_window,
            "state_before_pointer_windows": self.state_before.pointer_windows,
            "action_tokens": self.action.to_tokens(),
            "state_after_registers": self.state_after.registers,
            "state_after_pc": np.array([self.state_after.pc], dtype=np.int64),
            "state_after_pc_window": self.state_after.pc_window,
            "state_after_sp_window": self.state_after.sp_window,
            "state_after_pointer_windows": self.state_after.pointer_windows,
            "reward": np.array([self.reward], dtype=np.float32),
            "done": np.array([self.done], dtype=np.bool_),
        }


def collate_transitions(transitions: List[Transition]) -> Dict[str, np.ndarray]:
    """
    Collate a list of transitions into batched numpy arrays.
    
    Args:
        transitions: List of Transition objects
        
    Returns:
        Dictionary of batched numpy arrays
    """
    if not transitions:
        return {}
    
    # Convert each transition to dict
    dicts = [t.to_dict() for t in transitions]
    
    # Stack arrays
    result = {}
    for key in dicts[0].keys():
        result[key] = np.stack([d[key] for d in dicts])
    
    return result
