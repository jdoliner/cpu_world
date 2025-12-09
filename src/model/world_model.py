"""
World Model for RISC-V CPU state prediction.

This module implements the World Model - a feedforward network that predicts
the next CPU state given the current state and an action.

This is the "physics engine" that learns CPU semantics.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.env.riscv_env import (
    NUM_REGISTERS,
    NUM_OPCODES,
    MEMORY_WINDOW_SIZE,
    NUM_POINTER_REGS,
)
from src.model.encoder import StateEncoder, EncoderConfig, ActionEncoder


@dataclass
class WorldModelConfig:
    """Configuration for the World Model."""
    # Encoder config
    encoder_config: Optional[EncoderConfig] = None
    
    # Model dimensions
    d_model: int = 1024  # Main hidden dimension
    d_hidden: int = 2048  # FFN hidden dimension
    num_layers: int = 4  # Number of feedforward layers
    
    # Action encoding
    action_embed_dim: int = 256
    
    # Output dimensions
    num_registers: int = NUM_REGISTERS
    memory_window_size: int = MEMORY_WINDOW_SIZE
    num_pointer_windows: int = NUM_POINTER_REGS
    
    # Regularization
    dropout: float = 0.1
    
    # Training
    predict_memory: bool = True  # Whether to predict memory changes


class WorldModel(nn.Module):
    """
    World Model for predicting CPU state transitions.
    
    Given:
    - Current state S_t (registers + memory windows)
    - Action A_t (instruction to execute)
    
    Predicts:
    - Next state S_{t+1} (registers + memory windows)
    
    Architecture:
    1. Encode current state with StateEncoder
    2. Encode action with ActionEncoder
    3. Combine and pass through MLP layers
    4. Predict next state components
    """
    
    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__()
        self.config = config or WorldModelConfig()
        
        # Set up encoder config
        encoder_config = self.config.encoder_config or EncoderConfig()
        encoder_config.d_model = self.config.d_model
        
        # State encoder
        self.state_encoder = StateEncoder(encoder_config)
        
        # Action encoder
        self.action_encoder = ActionEncoder(
            num_opcodes=NUM_OPCODES,
            num_registers=NUM_REGISTERS,
            d_model=self.config.action_embed_dim,
        )
        
        # Combine state and action
        combined_dim = self.config.d_model + self.config.action_embed_dim
        
        # Main prediction network
        layers = []
        in_dim = combined_dim
        for i in range(self.config.num_layers - 1):
            layers.append(nn.Linear(in_dim, self.config.d_hidden))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.config.dropout))
            in_dim = self.config.d_hidden
        layers.append(nn.Linear(in_dim, self.config.d_model))
        layers.append(nn.LayerNorm(self.config.d_model))
        
        self.mlp = nn.Sequential(*layers)
        
        # Output heads
        
        # Register prediction: predict 32 registers as 4 bytes each (classification)
        # Each byte is a classification over 256 values
        self.register_head = nn.Linear(self.config.d_model, NUM_REGISTERS * 4 * 256)
        
        # Memory prediction (optional): predict changes to memory windows
        if self.config.predict_memory:
            # For each memory window, predict byte-level changes
            num_windows = 2 + self.config.num_pointer_windows
            self.memory_head = nn.Linear(
                self.config.d_model, 
                num_windows * MEMORY_WINDOW_SIZE * 256
            )
        else:
            self.memory_head = None
        
        # PC prediction: predict next PC (could also be derived from instruction)
        self.pc_head = nn.Linear(self.config.d_model, 4 * 256)  # 4 bytes
    
    def forward(
        self,
        registers: Tensor,
        pc_window: Tensor,
        sp_window: Tensor,
        pointer_windows: Tensor,
        action_tokens: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Predict next state given current state and action.
        
        Args:
            registers: [batch, 32] current register values
            pc_window: [batch, 64] current PC memory window
            sp_window: [batch, 64] current SP memory window
            pointer_windows: [batch, 3, 64] current pointer windows
            action_tokens: [batch, 4] action tokens [opcode, rd, rs1, rs2_or_imm]
            
        Returns:
            Dictionary with predictions:
            - register_logits: [batch, 32, 4, 256] logits for each register byte
            - pc_logits: [batch, 4, 256] logits for PC bytes
            - memory_logits: [batch, num_windows, window_size, 256] (if predict_memory)
        """
        batch_size = registers.shape[0]
        
        # Encode current state
        state_emb = self.state_encoder(registers, pc_window, sp_window, pointer_windows)
        
        # Encode action
        action_emb = self.action_encoder(action_tokens)
        
        # Combine state and action
        combined = torch.cat([state_emb, action_emb], dim=-1)
        
        # Pass through MLP
        features = self.mlp(combined)
        
        # Predict registers
        register_logits = self.register_head(features)
        register_logits = register_logits.view(batch_size, NUM_REGISTERS, 4, 256)
        
        # Predict PC
        pc_logits = self.pc_head(features)
        pc_logits = pc_logits.view(batch_size, 4, 256)
        
        outputs = {
            "register_logits": register_logits,
            "pc_logits": pc_logits,
        }
        
        # Predict memory changes
        if self.memory_head is not None:
            num_windows = 2 + self.config.num_pointer_windows
            memory_logits = self.memory_head(features)
            memory_logits = memory_logits.view(
                batch_size, num_windows, MEMORY_WINDOW_SIZE, 256
            )
            outputs["memory_logits"] = memory_logits
        
        return outputs
    
    def forward_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Forward pass using batch dictionary from dataloader.
        
        Args:
            batch: Dictionary with state_before_* and action_tokens keys
            
        Returns:
            Prediction dictionary
        """
        return self.forward(
            registers=batch["state_before_registers"],
            pc_window=batch["state_before_pc_window"],
            sp_window=batch["state_before_sp_window"],
            pointer_windows=batch["state_before_pointer_windows"],
            action_tokens=batch["action_tokens"],
        )
    
    def compute_loss(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Compute prediction loss.
        
        Args:
            predictions: Output from forward()
            targets: Dictionary with target state values
            
        Returns:
            Dictionary with loss components
        """
        losses = {}
        
        # Register loss: cross-entropy over byte predictions
        reg_logits = predictions["register_logits"]  # [batch, 32, 4, 256]
        reg_targets = self._int32_to_bytes(targets["registers"])  # [batch, 32, 4]
        
        # Reshape for cross-entropy
        batch_size = reg_logits.shape[0]
        reg_logits_flat = reg_logits.view(-1, 256)
        reg_targets_flat = reg_targets.view(-1).long()
        
        losses["register_loss"] = F.cross_entropy(reg_logits_flat, reg_targets_flat)
        
        # PC loss
        pc_logits = predictions["pc_logits"]  # [batch, 4, 256]
        pc_targets = self._int32_to_bytes(targets["pc"].squeeze(-1))  # [batch, 4]
        
        pc_logits_flat = pc_logits.view(-1, 256)
        pc_targets_flat = pc_targets.view(-1).long()
        
        losses["pc_loss"] = F.cross_entropy(pc_logits_flat, pc_targets_flat)
        
        # Memory loss (if applicable)
        if "memory_logits" in predictions:
            # Combine all memory windows into target
            pc_window = targets["pc_window"]  # [batch, 64]
            sp_window = targets["sp_window"]  # [batch, 64]
            ptr_windows = targets["pointer_windows"]  # [batch, 3, 64]
            
            # Stack all windows: [batch, 5, 64]
            all_windows = torch.cat([
                pc_window.unsqueeze(1),
                sp_window.unsqueeze(1),
                ptr_windows,
            ], dim=1)
            
            mem_logits = predictions["memory_logits"]  # [batch, 5, 64, 256]
            mem_logits_flat = mem_logits.view(-1, 256)
            mem_targets_flat = all_windows.view(-1).long()
            
            losses["memory_loss"] = F.cross_entropy(mem_logits_flat, mem_targets_flat)
        
        # Total loss
        total = losses["register_loss"] + losses["pc_loss"]
        if "memory_loss" in losses:
            total = total + 0.5 * losses["memory_loss"]  # Lower weight for memory
        losses["total_loss"] = total
        
        return losses
    
    def compute_loss_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Compute loss for a batch from the dataloader.
        
        Args:
            batch: Dictionary with state_before_*, action_tokens, and state_after_* keys
            
        Returns:
            Dictionary with loss components
        """
        predictions = self.forward_batch(batch)
        
        targets = {
            "registers": batch["state_after_registers"],
            "pc": batch["state_after_pc"],
            "pc_window": batch["state_after_pc_window"],
            "sp_window": batch["state_after_sp_window"],
            "pointer_windows": batch["state_after_pointer_windows"],
        }
        
        return self.compute_loss(predictions, targets)
    
    @staticmethod
    def _int32_to_bytes(x: Tensor) -> Tensor:
        """
        Convert int32 tensor to byte tensor.
        
        Args:
            x: Tensor of shape [...] with int32 values
            
        Returns:
            Tensor of shape [..., 4] with uint8 values (little-endian)
        """
        x = x.to(torch.int64) & 0xFFFFFFFF  # Ensure unsigned
        
        bytes_list = []
        for i in range(4):
            byte_i = ((x >> (i * 8)) & 0xFF)
            bytes_list.append(byte_i)
        
        return torch.stack(bytes_list, dim=-1)
    
    @staticmethod
    def _bytes_to_int32(bytes_tensor: Tensor) -> Tensor:
        """
        Convert byte tensor to int32 tensor.
        
        Args:
            bytes_tensor: Tensor of shape [..., 4] with uint8 values
            
        Returns:
            Tensor of shape [...] with int32 values
        """
        result = torch.zeros(bytes_tensor.shape[:-1], dtype=torch.int64, device=bytes_tensor.device)
        for i in range(4):
            result = result | (bytes_tensor[..., i].long() << (i * 8))
        
        # Convert to signed
        result = result.to(torch.int32)
        return result
    
    def predict_registers(self, predictions: Dict[str, Tensor]) -> Tensor:
        """
        Convert register logits to predicted register values.
        
        Args:
            predictions: Output from forward()
            
        Returns:
            Predicted registers of shape [batch, 32] as int32
        """
        reg_logits = predictions["register_logits"]  # [batch, 32, 4, 256]
        reg_bytes = reg_logits.argmax(dim=-1)  # [batch, 32, 4]
        return self._bytes_to_int32(reg_bytes)
    
    def compute_accuracy(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """
        Compute prediction accuracy metrics.
        
        Args:
            predictions: Output from forward()
            targets: Target state values
            
        Returns:
            Dictionary with accuracy metrics
        """
        # Register accuracy (exact match)
        pred_regs = self.predict_registers(predictions)
        target_regs = targets["registers"]
        reg_match = (pred_regs == target_regs).float()
        
        # Per-register accuracy
        reg_accuracy = reg_match.mean().item()
        
        # Byte-level accuracy
        reg_logits = predictions["register_logits"]
        reg_bytes_pred = reg_logits.argmax(dim=-1)
        reg_bytes_target = self._int32_to_bytes(target_regs)
        byte_accuracy = (reg_bytes_pred == reg_bytes_target).float().mean().item()
        
        # PC accuracy
        pc_logits = predictions["pc_logits"]
        pc_bytes_pred = pc_logits.argmax(dim=-1)
        pc_bytes_target = self._int32_to_bytes(targets["pc"].squeeze(-1))
        pc_byte_accuracy = (pc_bytes_pred == pc_bytes_target).float().mean().item()
        
        return {
            "register_accuracy": reg_accuracy,
            "register_byte_accuracy": byte_accuracy,
            "pc_byte_accuracy": pc_byte_accuracy,
        }


def create_world_model(config: Optional[WorldModelConfig] = None) -> WorldModel:
    """Factory function to create a World Model."""
    return WorldModel(config)
