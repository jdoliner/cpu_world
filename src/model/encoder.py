"""
State Encoder for RISC-V CPU states.

This module implements the StateEncoder that converts raw CPU observations
(registers + memory windows) into a dense latent vector representation.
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
    IMM_MIN,
    IMM_MAX,
)


@dataclass
class EncoderConfig:
    """Configuration for the StateEncoder."""
    # Model dimensions
    d_model: int = 1024  # Output embedding dimension
    d_hidden: int = 512  # Hidden layer dimension
    
    # Register encoding
    num_registers: int = NUM_REGISTERS
    register_embed_dim: int = 64  # Embedding dimension per register byte
    
    # Memory encoding
    memory_window_size: int = MEMORY_WINDOW_SIZE
    num_pointer_windows: int = NUM_POINTER_REGS
    memory_kernel_size: int = 8  # Conv1D kernel size
    memory_channels: int = 64  # Conv1D output channels
    
    # Dropout
    dropout: float = 0.1


class ByteEmbedding(nn.Module):
    """
    Embed 32-bit integer values by breaking them into 4 bytes.
    
    Each byte is embedded separately, then concatenated.
    This provides a balance between vocabulary size (256 per byte)
    and expressiveness.
    """
    
    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.embed_dim = embed_dim
        # 4 embedding tables, one per byte position
        self.byte_embeds = nn.ModuleList([
            nn.Embedding(256, embed_dim) for _ in range(4)
        ])
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Embed 32-bit integers.
        
        Args:
            x: Input tensor of shape [..., N] with int32 values
            
        Returns:
            Embedded tensor of shape [..., N, 4 * embed_dim]
        """
        # Convert to unsigned for byte extraction
        x = x.to(torch.int64)
        x = x & 0xFFFFFFFF  # Ensure positive
        
        # Extract bytes (little-endian)
        bytes_list = []
        for i in range(4):
            byte_i = ((x >> (i * 8)) & 0xFF).long()
            embedded = self.byte_embeds[i](byte_i)
            bytes_list.append(embedded)
        
        # Concatenate byte embeddings
        return torch.cat(bytes_list, dim=-1)


class MemoryEncoder(nn.Module):
    """
    Encode memory windows using Conv1D.
    
    Memory windows are sequences of bytes. We use 1D convolutions
    to extract local patterns (instruction patterns, stack frames, etc.)
    """
    
    def __init__(
        self,
        window_size: int = MEMORY_WINDOW_SIZE,
        kernel_size: int = 8,
        out_channels: int = 64,
        num_layers: int = 2,
    ):
        super().__init__()
        self.window_size = window_size
        
        # Initial embedding for bytes
        self.byte_embed = nn.Embedding(256, out_channels)
        
        # Conv layers
        layers = []
        for i in range(num_layers):
            layers.append(nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2))
            layers.append(nn.ReLU())
        self.conv_layers = nn.Sequential(*layers)
        
        # Global pooling output dimension
        self.out_dim = out_channels
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Encode memory window.
        
        Args:
            x: Input tensor of shape [batch, window_size] with uint8 values
            
        Returns:
            Encoded tensor of shape [batch, out_dim]
        """
        # Embed bytes: [batch, window_size, channels]
        embedded = self.byte_embed(x.long())
        
        # Transpose for Conv1d: [batch, channels, window_size]
        embedded = embedded.transpose(1, 2)
        
        # Apply convolutions
        features = self.conv_layers(embedded)
        
        # Global average pooling: [batch, channels]
        pooled = features.mean(dim=-1)
        
        return pooled


class ActionEncoder(nn.Module):
    """
    Encode action tokens into an embedding.
    
    Actions are [opcode, rd, rs1, rs2_or_imm] tokens.
    """
    
    def __init__(
        self,
        num_opcodes: int = NUM_OPCODES,
        num_registers: int = NUM_REGISTERS,
        imm_range: Tuple[int, int] = (IMM_MIN, IMM_MAX),
        d_model: int = 256,
    ):
        super().__init__()
        self.num_opcodes = num_opcodes
        self.num_registers = num_registers
        self.imm_min, self.imm_max = imm_range
        
        # Embedding tables
        self.opcode_embed = nn.Embedding(num_opcodes, d_model // 4)
        self.rd_embed = nn.Embedding(num_registers, d_model // 4)
        self.rs1_embed = nn.Embedding(num_registers, d_model // 4)
        
        # rs2_or_imm can be either register or immediate
        # We embed registers and project immediates separately, then combine
        self.rs2_embed = nn.Embedding(num_registers, d_model // 8)
        self.imm_proj = nn.Linear(1, d_model // 8)
        
        # Final projection
        self.out_proj = nn.Linear(d_model // 4 * 3 + d_model // 4, d_model)
        self.d_model = d_model
    
    def forward(self, action_tokens: Tensor) -> Tensor:
        """
        Encode action tokens.
        
        Args:
            action_tokens: Tensor of shape [batch, 4] with [opcode, rd, rs1, rs2_or_imm]
            
        Returns:
            Action embedding of shape [batch, d_model]
        """
        opcode = action_tokens[:, 0].long()
        rd = action_tokens[:, 1].long() % self.num_registers
        rs1 = action_tokens[:, 2].long() % self.num_registers
        rs2_or_imm = action_tokens[:, 3]
        
        # Embed discrete tokens
        opcode_emb = self.opcode_embed(opcode.clamp(0, self.num_opcodes - 1))
        rd_emb = self.rd_embed(rd)
        rs1_emb = self.rs1_embed(rs1)
        
        # For rs2_or_imm: use both register embedding and immediate projection
        rs2 = rs2_or_imm.long() % self.num_registers
        rs2_emb = self.rs2_embed(rs2)
        
        # Normalize immediate to [-1, 1]
        imm_normalized = rs2_or_imm.float().clamp(self.imm_min, self.imm_max)
        imm_normalized = (imm_normalized - self.imm_min) / (self.imm_max - self.imm_min) * 2 - 1
        imm_emb = self.imm_proj(imm_normalized.unsqueeze(-1))
        
        # Concatenate all embeddings
        combined = torch.cat([opcode_emb, rd_emb, rs1_emb, rs2_emb, imm_emb], dim=-1)
        
        return self.out_proj(combined)


class StateEncoder(nn.Module):
    """
    Encode full CPU state into a latent vector.
    
    Input:
    - Registers: 32 x int32 values
    - PC window: 64 bytes around program counter
    - SP window: 64 bytes around stack pointer
    - Pointer windows: 3 x 64 bytes around a0, a1, s0
    
    Output:
    - State vector of dimension d_model
    """
    
    def __init__(self, config: Optional[EncoderConfig] = None):
        super().__init__()
        self.config = config or EncoderConfig()
        
        # Register encoder
        self.register_encoder = ByteEmbedding(embed_dim=self.config.register_embed_dim)
        register_out_dim = self.config.num_registers * 4 * self.config.register_embed_dim
        
        # Memory encoders (shared weights for all windows)
        self.memory_encoder = MemoryEncoder(
            window_size=self.config.memory_window_size,
            kernel_size=self.config.memory_kernel_size,
            out_channels=self.config.memory_channels,
        )
        # Number of memory windows: PC + SP + pointer windows
        num_windows = 2 + self.config.num_pointer_windows
        memory_out_dim = num_windows * self.config.memory_channels
        
        # Combine register and memory features
        combined_dim = register_out_dim + memory_out_dim
        
        # MLP to project to final dimension
        self.proj = nn.Sequential(
            nn.Linear(combined_dim, self.config.d_hidden),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.d_hidden, self.config.d_model),
            nn.LayerNorm(self.config.d_model),
        )
        
        self.d_model = self.config.d_model
    
    def forward(
        self,
        registers: Tensor,
        pc_window: Tensor,
        sp_window: Tensor,
        pointer_windows: Tensor,
    ) -> Tensor:
        """
        Encode CPU state.
        
        Args:
            registers: [batch, 32] int32 register values
            pc_window: [batch, 64] uint8 memory bytes around PC
            sp_window: [batch, 64] uint8 memory bytes around SP
            pointer_windows: [batch, 3, 64] uint8 memory bytes around pointer registers
            
        Returns:
            State embedding of shape [batch, d_model]
        """
        batch_size = registers.shape[0]
        
        # Encode registers: [batch, 32, 4 * embed_dim] -> [batch, 32 * 4 * embed_dim]
        reg_emb = self.register_encoder(registers)
        reg_emb = reg_emb.view(batch_size, -1)
        
        # Encode memory windows
        pc_emb = self.memory_encoder(pc_window)
        sp_emb = self.memory_encoder(sp_window)
        
        # Encode pointer windows: [batch, 3, 64] -> [batch, 3 * channels]
        ptr_embs = []
        for i in range(pointer_windows.shape[1]):
            ptr_emb = self.memory_encoder(pointer_windows[:, i])
            ptr_embs.append(ptr_emb)
        ptr_emb = torch.cat(ptr_embs, dim=-1)
        
        # Combine all features
        combined = torch.cat([reg_emb, pc_emb, sp_emb, ptr_emb], dim=-1)
        
        # Project to final dimension
        state_vector = self.proj(combined)
        
        return state_vector
    
    def encode_observation_dict(self, obs_dict: Dict[str, Tensor]) -> Tensor:
        """
        Encode observation from dictionary format.
        
        Args:
            obs_dict: Dictionary with keys matching batch loader output
            
        Returns:
            State embedding
        """
        return self.forward(
            registers=obs_dict["registers"],
            pc_window=obs_dict["pc_window"],
            sp_window=obs_dict["sp_window"],
            pointer_windows=obs_dict["pointer_windows"],
        )
