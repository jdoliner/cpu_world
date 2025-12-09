"""
Unit tests for the RISC-V environment.
"""

import pytest
import numpy as np

from src.env.riscv_env import (
    RISCVEnv,
    EnvConfig,
    Action,
    Opcode,
    Observation,
    RISCVAssembler,
    TEXT_BASE,
    STACK_BASE,
    STACK_SIZE,
    DATA_BASE,
    NUM_REGISTERS,
    MEMORY_WINDOW_SIZE,
)


class TestRISCVAssembler:
    """Tests for the RISC-V assembler."""
    
    def test_encode_addi(self):
        """Test ADDI encoding."""
        # addi x1, x0, 10 should encode correctly
        encoded = RISCVAssembler.encode_addi(1, 0, 10)
        assert len(encoded) == 4
        # Verify it's a valid 32-bit instruction
        assert isinstance(encoded, bytes)
    
    def test_encode_add(self):
        """Test ADD encoding."""
        encoded = RISCVAssembler.encode_add(3, 1, 2)
        assert len(encoded) == 4
    
    def test_encode_nop(self):
        """Test NOP encoding (addi x0, x0, 0)."""
        encoded = RISCVAssembler.encode_nop()
        assert len(encoded) == 4
        # NOP should be addi x0, x0, 0
        expected = RISCVAssembler.encode_addi(0, 0, 0)
        assert encoded == expected


class TestRISCVEnv:
    """Tests for the RISC-V environment."""
    
    def test_env_creation(self):
        """Test that environment can be created."""
        env = RISCVEnv()
        assert env is not None
        env.close()
    
    def test_env_reset(self):
        """Test environment reset."""
        env = RISCVEnv()
        obs = env.reset()
        
        # Check observation structure
        assert isinstance(obs, Observation)
        assert obs.registers.shape == (32,)
        assert obs.pc == TEXT_BASE
        assert obs.pc_window.shape == (MEMORY_WINDOW_SIZE,)
        assert obs.sp_window.shape == (MEMORY_WINDOW_SIZE,)
        assert obs.pointer_windows.shape == (3, MEMORY_WINDOW_SIZE)
        
        # x0 is always 0
        assert obs.registers[0] == 0
        
        # SP should be at top of stack
        assert obs.registers[2] == STACK_BASE + STACK_SIZE - 4
        
        env.close()
    
    def test_addi_instruction(self):
        """Test ADDI x1, x0, 10 sets x1 to 10."""
        env = RISCVEnv()
        env.reset()
        
        action = Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=10)
        result = env.step(action)
        
        assert result.info.get("error") is None, f"Instruction failed: {result.info}"
        assert result.observation.registers[1] == 10
        assert result.observation.registers[0] == 0  # x0 unchanged
        
        env.close()
    
    def test_add_two_registers(self):
        """Test ADD rd, rs1, rs2."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = 5
        result = env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=5))
        assert result.info.get("error") is None
        assert result.observation.registers[1] == 5
        
        # Set x3 = 7 (avoid x2 which is SP)
        result = env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=7))
        assert result.info.get("error") is None
        assert result.observation.registers[3] == 7
        
        # ADD x4, x1, x3 -> x4 = 12
        # Note: for R-type, rs2_or_imm is interpreted as rs2 register index
        result = env.step(Action(opcode=Opcode.ADD, rd=4, rs1=1, rs2_or_imm=3))
        assert result.info.get("error") is None
        assert result.observation.registers[4] == 12
        
        env.close()
    
    def test_sub_instruction(self):
        """Test SUB instruction."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = 20
        env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=20))
        
        # Set x3 = 8
        env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=8))
        
        # SUB x4, x1, x3 -> x4 = 12
        result = env.step(Action(opcode=Opcode.SUB, rd=4, rs1=1, rs2_or_imm=3))
        assert result.info.get("error") is None
        assert result.observation.registers[4] == 12
        
        env.close()
    
    def test_negative_immediate(self):
        """Test negative immediate values."""
        env = RISCVEnv()
        env.reset()
        
        # ADDI x1, x0, -5
        result = env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=-5))
        assert result.info.get("error") is None
        assert result.observation.registers[1] == -5
        
        env.close()
    
    def test_logical_operations(self):
        """Test AND, OR, XOR operations."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = 0xFF
        env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=0xFF))
        
        # Set x3 = 0x0F
        env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=0x0F))
        
        # AND x4, x1, x3 -> x4 = 0x0F
        result = env.step(Action(opcode=Opcode.AND, rd=4, rs1=1, rs2_or_imm=3))
        assert result.info.get("error") is None
        assert result.observation.registers[4] == 0x0F
        
        # OR x5, x1, x3 -> x5 = 0xFF
        result = env.step(Action(opcode=Opcode.OR, rd=5, rs1=1, rs2_or_imm=3))
        assert result.info.get("error") is None
        assert result.observation.registers[5] == 0xFF
        
        # XOR x6, x1, x3 -> x6 = 0xF0
        result = env.step(Action(opcode=Opcode.XOR, rd=6, rs1=1, rs2_or_imm=3))
        assert result.info.get("error") is None
        assert result.observation.registers[6] == 0xF0
        
        env.close()
    
    def test_shift_operations(self):
        """Test shift operations."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = 8
        env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=8))
        
        # SLLI x3, x1, 2 -> x3 = 32
        result = env.step(Action(opcode=Opcode.SLLI, rd=3, rs1=1, rs2_or_imm=2))
        assert result.info.get("error") is None
        assert result.observation.registers[3] == 32
        
        # SRLI x4, x1, 1 -> x4 = 4
        result = env.step(Action(opcode=Opcode.SRLI, rd=4, rs1=1, rs2_or_imm=1))
        assert result.info.get("error") is None
        assert result.observation.registers[4] == 4
        
        env.close()
    
    def test_x0_always_zero(self):
        """Test that x0 always reads as zero."""
        env = RISCVEnv()
        env.reset()
        
        # Try to set x0 = 10 (should have no effect)
        result = env.step(Action(opcode=Opcode.ADDI, rd=0, rs1=0, rs2_or_imm=10))
        assert result.info.get("error") is None
        assert result.observation.registers[0] == 0
        
        env.close()
    
    def test_pc_advances(self):
        """Test that PC advances after each instruction."""
        env = RISCVEnv()
        obs = env.reset()
        initial_pc = obs.pc
        
        # Execute an instruction
        result = env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=10))
        
        # PC should advance by 4 (RISC-V instruction size)
        assert result.observation.pc == initial_pc + 4
        
        env.close()
    
    def test_max_steps_truncation(self):
        """Test that episode truncates after max steps."""
        config = EnvConfig(max_steps=5)
        env = RISCVEnv(config)
        env.reset()
        
        # Execute 5 steps
        for i in range(5):
            result = env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=i))
            if i < 4:
                assert not result.truncated
            else:
                assert result.truncated
        
        env.close()
    
    def test_nop_instruction(self):
        """Test NOP instruction."""
        env = RISCVEnv()
        obs = env.reset()
        initial_regs = obs.registers.copy()
        initial_pc = obs.pc
        
        # Execute NOP
        result = env.step(Action(opcode=Opcode.NOP))
        assert result.info.get("error") is None
        
        # Registers should be unchanged
        assert np.array_equal(result.observation.registers, initial_regs)
        # PC should still advance
        assert result.observation.pc == initial_pc + 4
        
        env.close()
    
    def test_action_to_bytes(self):
        """Test action to bytes encoding."""
        # Test ADDI
        action = Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=10)
        encoded = action.to_bytes()
        assert encoded is not None
        assert len(encoded) == 4
        
        # Test ADD
        action = Action(opcode=Opcode.ADD, rd=3, rs1=1, rs2_or_imm=2)
        encoded = action.to_bytes()
        assert encoded is not None
        assert len(encoded) == 4
    
    def test_action_tokens_roundtrip(self):
        """Test action token serialization/deserialization."""
        action = Action(opcode=Opcode.ADD, rd=5, rs1=10, rs2_or_imm=15)
        tokens = action.to_tokens()
        
        assert tokens.shape == (4,)
        
        reconstructed = Action.from_tokens(tokens)
        assert reconstructed.opcode == action.opcode
        assert reconstructed.rd == action.rd
        assert reconstructed.rs1 == action.rs1
        assert reconstructed.rs2_or_imm == action.rs2_or_imm
    
    def test_memory_randomization(self):
        """Test that memory is randomized on reset."""
        env = RISCVEnv(EnvConfig(randomize_memory=True, seed=42))
        obs1 = env.reset(seed=42)
        
        env2 = RISCVEnv(EnvConfig(randomize_memory=True, seed=43))
        obs2 = env2.reset(seed=43)
        
        # Stack windows should be different (randomized)
        assert not np.array_equal(obs1.sp_window, obs2.sp_window)
        
        env.close()
        env2.close()
    
    def test_deterministic_reset(self):
        """Test that reset with same seed is deterministic."""
        env = RISCVEnv(EnvConfig(randomize_memory=True, seed=42))
        obs1 = env.reset(seed=42)
        
        env2 = RISCVEnv(EnvConfig(randomize_memory=True, seed=42))
        obs2 = env2.reset(seed=42)
        
        # Same seed should give same randomization
        assert np.array_equal(obs1.sp_window, obs2.sp_window)
        
        env.close()
        env2.close()
    
    def test_observation_to_dict(self):
        """Test observation conversion to dictionary."""
        env = RISCVEnv()
        obs = env.reset()
        
        d = obs.to_dict()
        assert "registers" in d
        assert "pc" in d
        assert "pc_window" in d
        assert "sp_window" in d
        assert "pointer_windows" in d
        
        assert d["registers"].shape == (32,)
        assert d["pc"].shape == (1,)
        
        env.close()


class TestLoadStore:
    """Tests for load/store operations."""
    
    def test_store_and_load_to_data_segment(self):
        """Test SW followed by LW to DATA segment."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = DATA_BASE using LUI (upper 20 bits)
        # DATA_BASE = 0x20000 = 0x20 << 12
        # LUI takes the 20-bit value directly (0x20), result is x1 = 0x20000
        env.step(Action(opcode=Opcode.LUI, rd=1, rs1=0, rs2_or_imm=0x20))
        
        # Set x3 = 0x42 (value to store)
        env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=0x42))
        
        # Store x3 to address in x1: SW x3, 0(x1)
        # Note: for SW, we use rd as the source register
        result = env.step(Action(opcode=Opcode.SW, rd=3, rs1=1, rs2_or_imm=0))
        assert result.info.get("error") is None, f"SW failed: {result.info}"
        
        # Clear x4
        env.step(Action(opcode=Opcode.ADDI, rd=4, rs1=0, rs2_or_imm=0))
        
        # Load back: LW x4, 0(x1)
        result = env.step(Action(opcode=Opcode.LW, rd=4, rs1=1, rs2_or_imm=0))
        assert result.info.get("error") is None, f"LW failed: {result.info}"
        
        # x4 should have the stored value
        assert result.observation.registers[4] == 0x42
        
        env.close()


class TestBranching:
    """Tests for branch and jump instructions."""
    
    def test_beq_not_taken(self):
        """Test BEQ when branch is not taken."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = 5, x3 = 10
        env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=5))
        result = env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=10))
        pc_before_branch = result.observation.pc
        
        # BEQ x1, x3, 8 -> should NOT jump (x1 != x3)
        # For branch: rs1=x1, rd=x3 (as rs2), rs2_or_imm=offset
        result = env.step(Action(opcode=Opcode.BEQ, rd=3, rs1=1, rs2_or_imm=8))
        assert result.info.get("error") is None
        
        # PC should advance normally (by 4)
        assert result.observation.pc == pc_before_branch + 4
        
        env.close()
    
    def test_beq_taken(self):
        """Test BEQ when branch is taken."""
        env = RISCVEnv()
        env.reset()
        
        # Set x1 = x3 = 5
        env.step(Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=5))
        result = env.step(Action(opcode=Opcode.ADDI, rd=3, rs1=0, rs2_or_imm=5))
        pc_before_branch = result.observation.pc
        
        # BEQ x1, x3, 8 -> should jump (x1 == x3)
        result = env.step(Action(opcode=Opcode.BEQ, rd=3, rs1=1, rs2_or_imm=8))
        assert result.info.get("error") is None
        
        # PC should jump forward by 8
        assert result.observation.pc == pc_before_branch + 8
        
        env.close()
    
    def test_jal(self):
        """Test JAL instruction."""
        env = RISCVEnv()
        obs = env.reset()
        initial_pc = obs.pc
        
        # JAL x1, 8 -> jump forward 8, store return address in x1
        result = env.step(Action(opcode=Opcode.JAL, rd=1, rs1=0, rs2_or_imm=8))
        assert result.info.get("error") is None, f"JAL failed: {result.info}"
        
        # x1 should contain return address (PC + 4)
        assert result.observation.registers[1] == initial_pc + 4
        
        # PC should be at initial_pc + 8
        assert result.observation.pc == initial_pc + 8
        
        env.close()


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_invalid_opcode(self):
        """Test that invalid opcode is handled gracefully."""
        action = Action(opcode=999, rd=1, rs1=0, rs2_or_imm=10)
        encoded = action.to_bytes()
        assert encoded is None
    
    def test_immediate_clamping(self):
        """Test that immediates are clamped to valid range."""
        env = RISCVEnv()
        env.reset()
        
        # Very large immediate should be clamped
        action = Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=10000)
        result = env.step(action)
        # Should still execute (clamped to 2047)
        assert result.info.get("error") is None
        assert result.observation.registers[1] == 2047
        
        env.close()
    
    def test_register_wrapping(self):
        """Test that register indices wrap correctly."""
        env = RISCVEnv()
        env.reset()
        
        # Register 35 should wrap to 3
        action = Action(opcode=Opcode.ADDI, rd=35, rs1=0, rs2_or_imm=42)
        result = env.step(action)
        assert result.info.get("error") is None
        # 35 % 32 = 3
        assert result.observation.registers[3] == 42
        
        env.close()


class TestAssemblyString:
    """Tests for assembly string generation."""
    
    def test_to_assembly_str(self):
        """Test assembly string generation."""
        action = Action(opcode=Opcode.ADDI, rd=1, rs1=0, rs2_or_imm=10)
        assert action.to_assembly_str() == "addi x1, x0, 10"
        
        action = Action(opcode=Opcode.ADD, rd=3, rs1=1, rs2_or_imm=2)
        assert action.to_assembly_str() == "add x3, x1, x2"
        
        action = Action(opcode=Opcode.NOP)
        assert action.to_assembly_str() == "nop"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
