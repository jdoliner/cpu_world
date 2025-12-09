"""
Policy Model for RISC-V code generation.

This module implements the PolicyTransformer - an autoregressive model that
generates assembly instructions conditioned on the current state and goal.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.env.riscv_env import (
    NUM_REGISTERS,
    NUM_OPCODES,
    IMM_MIN,
    IMM_MAX,
    Action,
)
from src.model.encoder import StateEncoder, EncoderConfig, ActionEncoder


class GradientMethod(Enum):
    """Gradient estimation method for discrete actions."""
    GUMBEL_SOFTMAX = "gumbel"
    REINFORCE = "reinforce"
    HYBRID = "hybrid"


@dataclass
class PolicyConfig:
    """Configuration for the Policy model."""
    # Encoder config
    encoder_config: Optional[EncoderConfig] = None
    
    # Model dimensions
    d_model: int = 1024
    d_hidden: int = 2048
    num_layers: int = 6
    num_heads: int = 8
    
    # Action space
    num_opcodes: int = NUM_OPCODES
    num_registers: int = NUM_REGISTERS
    imm_min: int = IMM_MIN
    imm_max: int = IMM_MAX
    
    # Regularization
    dropout: float = 0.1
    
    # Gradient method
    gradient_method: GradientMethod = GradientMethod.HYBRID
    gumbel_temperature: float = 1.0
    
    # Generation
    max_sequence_length: int = 100


class TransformerBlock(nn.Module):
    """Standard Transformer decoder block."""
    
    def __init__(self, d_model: int, num_heads: int, d_hidden: int, dropout: float = 0.1):
        super().__init__()
        
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model),
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        context: Tensor,
        self_attn_mask: Optional[Tensor] = None,
        cross_attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, seq_len, d_model]
            context: Context tensor [batch, context_len, d_model]
            self_attn_mask: Causal mask for self-attention
            cross_attn_mask: Mask for cross-attention
            
        Returns:
            Output tensor [batch, seq_len, d_model]
        """
        # Self-attention
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, attn_mask=self_attn_mask)
        x = residual + self.dropout(x)
        
        # Cross-attention to context
        residual = x
        x = self.norm2(x)
        x, _ = self.cross_attn(x, context, context, attn_mask=cross_attn_mask)
        x = residual + self.dropout(x)
        
        # FFN
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = residual + self.dropout(x)
        
        return x


class PolicyTransformer(nn.Module):
    """
    Policy model for generating RISC-V assembly.
    
    Architecture:
    1. Encode current state (where we are)
    2. Encode goal state (where we want to go)
    3. Cross-attend to both encodings
    4. Generate action sequence autoregressively
    """
    
    def __init__(self, config: Optional[PolicyConfig] = None):
        super().__init__()
        self.config = config or PolicyConfig()
        
        # Set up encoder config
        encoder_config = self.config.encoder_config or EncoderConfig()
        encoder_config.d_model = self.config.d_model
        
        # State encoders
        self.state_encoder = StateEncoder(encoder_config)
        self.goal_encoder = StateEncoder(encoder_config)  # Separate encoder for goal
        
        # Action token embeddings
        self.action_encoder = ActionEncoder(
            num_opcodes=self.config.num_opcodes,
            num_registers=self.config.num_registers,
            d_model=self.config.d_model,
        )
        
        # Positional encoding for action sequence
        self.pos_encoding = nn.Embedding(self.config.max_sequence_length, self.config.d_model)
        
        # Transformer decoder layers
        self.layers = nn.ModuleList([
            TransformerBlock(
                self.config.d_model,
                self.config.num_heads,
                self.config.d_hidden,
                self.config.dropout,
            )
            for _ in range(self.config.num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(self.config.d_model)
        
        # Output heads for action tokens
        self.opcode_head = nn.Linear(self.config.d_model, self.config.num_opcodes)
        self.rd_head = nn.Linear(self.config.d_model, self.config.num_registers)
        self.rs1_head = nn.Linear(self.config.d_model, self.config.num_registers)
        self.rs2_head = nn.Linear(self.config.d_model, self.config.num_registers)
        self.imm_head = nn.Linear(self.config.d_model, 1)  # Continuous immediate
        
        # Gumbel temperature (for gumbel-softmax)
        self.register_buffer("gumbel_temperature", torch.tensor(self.config.gumbel_temperature))
    
    def _get_causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        """Create causal attention mask."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def encode_context(
        self,
        current_state: Dict[str, Tensor],
        goal_state: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """
        Encode current and goal states into context.
        
        Args:
            current_state: Dictionary with current state tensors
            goal_state: Optional dictionary with goal state tensors
            
        Returns:
            Context tensor [batch, context_len, d_model]
        """
        # Encode current state
        current_emb = self.state_encoder.encode_observation_dict(current_state)
        current_emb = current_emb.unsqueeze(1)  # [batch, 1, d_model]
        
        if goal_state is not None:
            # Encode goal state
            goal_emb = self.goal_encoder.encode_observation_dict(goal_state)
            goal_emb = goal_emb.unsqueeze(1)  # [batch, 1, d_model]
            
            # Concatenate
            context = torch.cat([current_emb, goal_emb], dim=1)  # [batch, 2, d_model]
        else:
            context = current_emb
        
        return context
    
    def forward(
        self,
        context: Tensor,
        action_tokens: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Forward pass.
        
        Args:
            context: Context from encode_context [batch, context_len, d_model]
            action_tokens: Previous action tokens [batch, seq_len, 4] (for teacher forcing)
            positions: Position indices [batch, seq_len]
            
        Returns:
            Dictionary with logits for each action component
        """
        batch_size = context.shape[0]
        
        if action_tokens is None:
            # Start with zeros for first prediction
            seq_len = 1
            x = torch.zeros(batch_size, 1, self.config.d_model, device=context.device)
            if positions is None:
                positions = torch.zeros(batch_size, 1, dtype=torch.long, device=context.device)
        else:
            # Encode previous actions
            x = self.action_encoder(action_tokens.view(-1, 4))
            seq_len = action_tokens.shape[1]
            x = x.view(batch_size, seq_len, -1)
            
            if positions is None:
                positions = torch.arange(seq_len, device=context.device).unsqueeze(0).expand(batch_size, -1)
        
        # Add positional encoding
        pos_emb = self.pos_encoding(positions)
        x = x + pos_emb
        
        # Create causal mask
        causal_mask = self._get_causal_mask(seq_len, context.device)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, context, self_attn_mask=causal_mask)
        
        x = self.final_norm(x)
        
        # Output heads
        return {
            "opcode_logits": self.opcode_head(x),
            "rd_logits": self.rd_head(x),
            "rs1_logits": self.rs1_head(x),
            "rs2_logits": self.rs2_head(x),
            "imm": self.imm_head(x),
        }
    
    def sample_action(
        self,
        logits: Dict[str, Tensor],
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Sample action from logits.
        
        Args:
            logits: Output from forward()
            temperature: Sampling temperature
            deterministic: If True, use argmax instead of sampling
            
        Returns:
            Tuple of (action_tokens, log_probs)
        """
        batch_size = logits["opcode_logits"].shape[0]
        seq_len = logits["opcode_logits"].shape[1]
        
        log_probs = {}
        
        # Sample opcode
        opcode_logits = logits["opcode_logits"] / temperature
        if deterministic:
            opcode = opcode_logits.argmax(dim=-1)
        else:
            opcode = torch.distributions.Categorical(logits=opcode_logits).sample()
        log_probs["opcode"] = F.log_softmax(opcode_logits, dim=-1).gather(-1, opcode.unsqueeze(-1)).squeeze(-1)
        
        # Sample rd
        rd_logits = logits["rd_logits"] / temperature
        if deterministic:
            rd = rd_logits.argmax(dim=-1)
        else:
            rd = torch.distributions.Categorical(logits=rd_logits).sample()
        log_probs["rd"] = F.log_softmax(rd_logits, dim=-1).gather(-1, rd.unsqueeze(-1)).squeeze(-1)
        
        # Sample rs1
        rs1_logits = logits["rs1_logits"] / temperature
        if deterministic:
            rs1 = rs1_logits.argmax(dim=-1)
        else:
            rs1 = torch.distributions.Categorical(logits=rs1_logits).sample()
        log_probs["rs1"] = F.log_softmax(rs1_logits, dim=-1).gather(-1, rs1.unsqueeze(-1)).squeeze(-1)
        
        # Sample rs2 (for R-type instructions)
        rs2_logits = logits["rs2_logits"] / temperature
        if deterministic:
            rs2 = rs2_logits.argmax(dim=-1)
        else:
            rs2 = torch.distributions.Categorical(logits=rs2_logits).sample()
        log_probs["rs2"] = F.log_softmax(rs2_logits, dim=-1).gather(-1, rs2.unsqueeze(-1)).squeeze(-1)
        
        # Immediate value (continuous, scaled)
        imm = logits["imm"].squeeze(-1)  # [batch, seq_len]
        imm_scaled = (torch.tanh(imm) * (self.config.imm_max - self.config.imm_min) / 2).long()
        
        # Combine tokens
        action_tokens = torch.stack([opcode, rd, rs1, imm_scaled], dim=-1)  # [batch, seq_len, 4]
        
        return action_tokens, log_probs
    
    def sample_action_gumbel(
        self,
        logits: Dict[str, Tensor],
        temperature: Optional[float] = None,
    ) -> Dict[str, Tensor]:
        """
        Sample action using Gumbel-Softmax (differentiable).
        
        Args:
            logits: Output from forward()
            temperature: Gumbel temperature (default: self.gumbel_temperature)
            
        Returns:
            Dictionary with one-hot samples for each component
        """
        if temperature is None:
            gumbel_temp: Tensor = self.gumbel_temperature  # type: ignore
            temperature = float(gumbel_temp.item())
        
        samples: Dict[str, Tensor] = {}
        
        # Gumbel-softmax for discrete components
        samples["opcode"] = F.gumbel_softmax(logits["opcode_logits"], tau=temperature, hard=True)
        samples["rd"] = F.gumbel_softmax(logits["rd_logits"], tau=temperature, hard=True)
        samples["rs1"] = F.gumbel_softmax(logits["rs1_logits"], tau=temperature, hard=True)
        samples["rs2"] = F.gumbel_softmax(logits["rs2_logits"], tau=temperature, hard=True)
        
        # Immediate (continuous)
        samples["imm"] = torch.tanh(logits["imm"])
        
        return samples
    
    @torch.no_grad()
    def generate(
        self,
        current_state: Dict[str, Tensor],
        goal_state: Optional[Dict[str, Tensor]] = None,
        max_length: int = 10,
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> List[Action]:
        """
        Generate a sequence of actions.
        
        Args:
            current_state: Current state dictionary
            goal_state: Goal state dictionary
            max_length: Maximum sequence length
            temperature: Sampling temperature
            deterministic: If True, use greedy decoding
            
        Returns:
            List of Action objects
        """
        self.eval()
        
        # Encode context
        context = self.encode_context(current_state, goal_state)
        
        actions = []
        action_history = None
        
        for step in range(max_length):
            # Forward pass
            logits = self.forward(context, action_history)
            
            # Sample action (take last position)
            action_tokens, _ = self.sample_action(
                {k: v[:, -1:] for k, v in logits.items()},
                temperature=temperature,
                deterministic=deterministic,
            )
            
            # Convert to Action
            tokens = action_tokens[0, 0].cpu().numpy()
            action = Action(
                opcode=int(tokens[0]),
                rd=int(tokens[1]),
                rs1=int(tokens[2]),
                rs2_or_imm=int(tokens[3]),
            )
            actions.append(action)
            
            # Update history
            if action_history is None:
                action_history = action_tokens
            else:
                action_history = torch.cat([action_history, action_tokens], dim=1)
        
        return actions
    
    def compute_loss_supervised(
        self,
        context: Tensor,
        target_actions: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Compute supervised loss (teacher forcing).
        
        Args:
            context: Context from encode_context
            target_actions: Target action tokens [batch, seq_len, 4]
            
        Returns:
            Dictionary with loss components
        """
        batch_size, seq_len, _ = target_actions.shape
        
        # Shift targets for next-token prediction
        # Input: [<start>, a1, a2, ..., a_{n-1}]
        # Target: [a1, a2, ..., a_n]
        
        # Create input by prepending zeros
        input_actions = torch.cat([
            torch.zeros(batch_size, 1, 4, device=target_actions.device, dtype=target_actions.dtype),
            target_actions[:, :-1],
        ], dim=1)
        
        # Forward pass
        logits = self.forward(context, input_actions)
        
        losses = {}
        
        # Opcode loss
        opcode_logits = logits["opcode_logits"].view(-1, self.config.num_opcodes)
        opcode_targets = target_actions[:, :, 0].view(-1).long()
        losses["opcode_loss"] = F.cross_entropy(opcode_logits, opcode_targets)
        
        # Register losses
        rd_logits = logits["rd_logits"].view(-1, self.config.num_registers)
        rd_targets = target_actions[:, :, 1].view(-1).long() % self.config.num_registers
        losses["rd_loss"] = F.cross_entropy(rd_logits, rd_targets)
        
        rs1_logits = logits["rs1_logits"].view(-1, self.config.num_registers)
        rs1_targets = target_actions[:, :, 2].view(-1).long() % self.config.num_registers
        losses["rs1_loss"] = F.cross_entropy(rs1_logits, rs1_targets)
        
        rs2_logits = logits["rs2_logits"].view(-1, self.config.num_registers)
        rs2_targets = target_actions[:, :, 3].view(-1).long() % self.config.num_registers
        losses["rs2_loss"] = F.cross_entropy(rs2_logits, rs2_targets)
        
        # Total loss
        losses["total_loss"] = (
            losses["opcode_loss"] + 
            losses["rd_loss"] + 
            losses["rs1_loss"] + 
            losses["rs2_loss"]
        )
        
        return losses
    
    def compute_loss_reinforce(
        self,
        context: Tensor,
        rewards: Tensor,
        action_tokens: Tensor,
        log_probs: Dict[str, Tensor],
        baseline: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Compute REINFORCE loss.
        
        Args:
            context: Context from encode_context
            rewards: Reward tensor [batch, seq_len] or [batch]
            action_tokens: Sampled action tokens [batch, seq_len, 4]
            log_probs: Log probabilities from sample_action
            baseline: Optional baseline for variance reduction
            
        Returns:
            Dictionary with loss components
        """
        # Compute advantage
        if baseline is not None:
            advantage = rewards - baseline
        else:
            advantage = rewards
        
        # Ensure advantage has right shape
        if advantage.dim() == 1:
            advantage = advantage.unsqueeze(1)  # [batch, 1]
        
        # Policy gradient loss: -E[A * log_pi(a)]
        total_log_prob = (
            log_probs["opcode"] + 
            log_probs["rd"] + 
            log_probs["rs1"] + 
            log_probs["rs2"]
        )  # [batch, seq_len]
        
        # Weight by advantage
        policy_loss = -(advantage * total_log_prob).mean()
        
        # Entropy bonus for exploration
        # (would need to compute entropy from logits)
        
        return {
            "policy_loss": policy_loss,
            "total_loss": policy_loss,
        }


def create_policy(config: Optional[PolicyConfig] = None) -> PolicyTransformer:
    """Factory function to create a Policy model."""
    return PolicyTransformer(config)
