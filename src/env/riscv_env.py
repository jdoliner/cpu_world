"""
RISC-V 32-bit Environment using Unicorn emulator.

This module provides a Gymnasium-like environment for executing RISC-V assembly
instructions and observing CPU state transitions.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Tuple, Dict, Any
import struct
import logging

import numpy as np
from unicorn import Uc, UC_ARCH_RISCV, UC_MODE_RISCV32, UcError
from unicorn.riscv_const import (
    UC_RISCV_REG_PC,
    UC_RISCV_REG_X0, UC_RISCV_REG_X1, UC_RISCV_REG_X2, UC_RISCV_REG_X3,
    UC_RISCV_REG_X4, UC_RISCV_REG_X5, UC_RISCV_REG_X6, UC_RISCV_REG_X7,
    UC_RISCV_REG_X8, UC_RISCV_REG_X9, UC_RISCV_REG_X10, UC_RISCV_REG_X11,
    UC_RISCV_REG_X12, UC_RISCV_REG_X13, UC_RISCV_REG_X14, UC_RISCV_REG_X15,
    UC_RISCV_REG_X16, UC_RISCV_REG_X17, UC_RISCV_REG_X18, UC_RISCV_REG_X19,
    UC_RISCV_REG_X20, UC_RISCV_REG_X21, UC_RISCV_REG_X22, UC_RISCV_REG_X23,
    UC_RISCV_REG_X24, UC_RISCV_REG_X25, UC_RISCV_REG_X26, UC_RISCV_REG_X27,
    UC_RISCV_REG_X28, UC_RISCV_REG_X29, UC_RISCV_REG_X30, UC_RISCV_REG_X31,
)

logger = logging.getLogger(__name__)

# Register mapping for easy iteration
RISCV_REGS = [
    UC_RISCV_REG_X0, UC_RISCV_REG_X1, UC_RISCV_REG_X2, UC_RISCV_REG_X3,
    UC_RISCV_REG_X4, UC_RISCV_REG_X5, UC_RISCV_REG_X6, UC_RISCV_REG_X7,
    UC_RISCV_REG_X8, UC_RISCV_REG_X9, UC_RISCV_REG_X10, UC_RISCV_REG_X11,
    UC_RISCV_REG_X12, UC_RISCV_REG_X13, UC_RISCV_REG_X14, UC_RISCV_REG_X15,
    UC_RISCV_REG_X16, UC_RISCV_REG_X17, UC_RISCV_REG_X18, UC_RISCV_REG_X19,
    UC_RISCV_REG_X20, UC_RISCV_REG_X21, UC_RISCV_REG_X22, UC_RISCV_REG_X23,
    UC_RISCV_REG_X24, UC_RISCV_REG_X25, UC_RISCV_REG_X26, UC_RISCV_REG_X27,
    UC_RISCV_REG_X28, UC_RISCV_REG_X29, UC_RISCV_REG_X30, UC_RISCV_REG_X31,
]


class Opcode(IntEnum):
    """Supported RISC-V opcodes (Tier 1 subset)."""
    ADD = 0
    ADDI = 1
    SUB = 2
    AND = 3
    ANDI = 4
    OR = 5
    ORI = 6
    XOR = 7
    XORI = 8
    SLL = 9
    SLLI = 10
    SRL = 11
    SRLI = 12
    SRA = 13
    SRAI = 14
    SLT = 15
    SLTI = 16
    SLTU = 17
    SLTIU = 18
    LW = 19
    SW = 20
    LB = 21
    LH = 22
    LBU = 23
    LHU = 24
    SB = 25
    SH = 26
    BEQ = 27
    BNE = 28
    BLT = 29
    BGE = 30
    BLTU = 31
    BGEU = 32
    JAL = 33
    JALR = 34
    LUI = 35
    AUIPC = 36
    # Special tokens
    NOP = 37


# Number of opcodes and registers
NUM_OPCODES = len(Opcode)
NUM_REGISTERS = 32

# Immediate range for I-type instructions (12-bit signed)
IMM_MIN = -2048
IMM_MAX = 2047
IMM_RANGE = IMM_MAX - IMM_MIN + 1

# Memory layout
TEXT_BASE = 0x10000
TEXT_SIZE = 0x10000  # 64KB for code

DATA_BASE = 0x20000
DATA_SIZE = 0x10000  # 64KB for data

STACK_BASE = 0x30000
STACK_SIZE = 0x10000  # 64KB for stack (grows down from STACK_BASE + STACK_SIZE)

HEAP_BASE = 0x40000
HEAP_SIZE = 0x10000  # 64KB for heap

# Observation parameters
MEMORY_WINDOW_SIZE = 64  # bytes (±32 around address)
NUM_POINTER_REGS = 3  # a0 (x10), a1 (x11), s0/fp (x8)
POINTER_REG_INDICES = [10, 11, 8]  # x10, x11, x8


# ============================================================================
# RISC-V Assembler
# ============================================================================
# Custom assembler for RV32I subset - no external dependencies needed

def _sign_extend(value: int, bits: int) -> int:
    """Sign extend a value to the given number of bits."""
    sign_bit = 1 << (bits - 1)
    return (value & (sign_bit - 1)) - (value & sign_bit)


def _encode_r_type(opcode: int, rd: int, funct3: int, rs1: int, rs2: int, funct7: int) -> bytes:
    """Encode R-type instruction: opcode[6:0] | rd[11:7] | funct3[14:12] | rs1[19:15] | rs2[24:20] | funct7[31:25]"""
    instr = (opcode & 0x7F) | ((rd & 0x1F) << 7) | ((funct3 & 0x7) << 12) | \
            ((rs1 & 0x1F) << 15) | ((rs2 & 0x1F) << 20) | ((funct7 & 0x7F) << 25)
    return struct.pack('<I', instr)


def _encode_i_type(opcode: int, rd: int, funct3: int, rs1: int, imm: int) -> bytes:
    """Encode I-type instruction: opcode[6:0] | rd[11:7] | funct3[14:12] | rs1[19:15] | imm[31:20]"""
    imm = imm & 0xFFF  # 12-bit immediate
    instr = (opcode & 0x7F) | ((rd & 0x1F) << 7) | ((funct3 & 0x7) << 12) | \
            ((rs1 & 0x1F) << 15) | (imm << 20)
    return struct.pack('<I', instr)


def _encode_s_type(opcode: int, funct3: int, rs1: int, rs2: int, imm: int) -> bytes:
    """Encode S-type instruction: opcode[6:0] | imm[4:0][11:7] | funct3[14:12] | rs1[19:15] | rs2[24:20] | imm[11:5][31:25]"""
    imm = imm & 0xFFF  # 12-bit immediate
    imm_4_0 = imm & 0x1F
    imm_11_5 = (imm >> 5) & 0x7F
    instr = (opcode & 0x7F) | (imm_4_0 << 7) | ((funct3 & 0x7) << 12) | \
            ((rs1 & 0x1F) << 15) | ((rs2 & 0x1F) << 20) | (imm_11_5 << 25)
    return struct.pack('<I', instr)


def _encode_b_type(opcode: int, funct3: int, rs1: int, rs2: int, imm: int) -> bytes:
    """Encode B-type instruction with branch offset."""
    imm = imm & 0x1FFE  # 13-bit immediate, bit 0 always 0
    imm_11 = (imm >> 11) & 0x1
    imm_4_1 = (imm >> 1) & 0xF
    imm_10_5 = (imm >> 5) & 0x3F
    imm_12 = (imm >> 12) & 0x1
    instr = (opcode & 0x7F) | (imm_11 << 7) | (imm_4_1 << 8) | ((funct3 & 0x7) << 12) | \
            ((rs1 & 0x1F) << 15) | ((rs2 & 0x1F) << 20) | (imm_10_5 << 25) | (imm_12 << 31)
    return struct.pack('<I', instr)


def _encode_u_type(opcode: int, rd: int, imm: int) -> bytes:
    """Encode U-type instruction: opcode[6:0] | rd[11:7] | imm[31:12]"""
    imm = imm & 0xFFFFF  # 20-bit immediate
    instr = (opcode & 0x7F) | ((rd & 0x1F) << 7) | (imm << 12)
    return struct.pack('<I', instr)


def _encode_j_type(opcode: int, rd: int, imm: int) -> bytes:
    """Encode J-type instruction (JAL)."""
    imm = imm & 0x1FFFFE  # 21-bit immediate, bit 0 always 0
    imm_20 = (imm >> 20) & 0x1
    imm_10_1 = (imm >> 1) & 0x3FF
    imm_11 = (imm >> 11) & 0x1
    imm_19_12 = (imm >> 12) & 0xFF
    instr = (opcode & 0x7F) | ((rd & 0x1F) << 7) | (imm_19_12 << 12) | \
            (imm_11 << 20) | (imm_10_1 << 21) | (imm_20 << 31)
    return struct.pack('<I', instr)


class RISCVAssembler:
    """
    Minimal RISC-V RV32I assembler.
    
    Encodes instructions directly to bytes without parsing assembly text.
    This is faster and more reliable for our use case.
    """
    
    # RISC-V opcode constants
    OP_LUI    = 0b0110111
    OP_AUIPC  = 0b0010111
    OP_JAL    = 0b1101111
    OP_JALR   = 0b1100111
    OP_BRANCH = 0b1100011
    OP_LOAD   = 0b0000011
    OP_STORE  = 0b0100011
    OP_IMM    = 0b0010011
    OP_REG    = 0b0110011
    
    @staticmethod
    def encode_add(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b000, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_sub(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b000, rs1, rs2, 0b0100000)
    
    @staticmethod
    def encode_and(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b111, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_or(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b110, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_xor(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b100, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_sll(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b001, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_srl(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b101, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_sra(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b101, rs1, rs2, 0b0100000)
    
    @staticmethod
    def encode_slt(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b010, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_sltu(rd: int, rs1: int, rs2: int) -> bytes:
        return _encode_r_type(RISCVAssembler.OP_REG, rd, 0b011, rs1, rs2, 0b0000000)
    
    @staticmethod
    def encode_addi(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b000, rs1, imm)
    
    @staticmethod
    def encode_andi(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b111, rs1, imm)
    
    @staticmethod
    def encode_ori(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b110, rs1, imm)
    
    @staticmethod
    def encode_xori(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b100, rs1, imm)
    
    @staticmethod
    def encode_slti(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b010, rs1, imm)
    
    @staticmethod
    def encode_sltiu(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b011, rs1, imm)
    
    @staticmethod
    def encode_slli(rd: int, rs1: int, shamt: int) -> bytes:
        # SLLI uses I-type with shamt in lower 5 bits of imm
        imm = shamt & 0x1F
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b001, rs1, imm)
    
    @staticmethod
    def encode_srli(rd: int, rs1: int, shamt: int) -> bytes:
        imm = shamt & 0x1F
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b101, rs1, imm)
    
    @staticmethod
    def encode_srai(rd: int, rs1: int, shamt: int) -> bytes:
        imm = (shamt & 0x1F) | 0x400  # bit 10 set for arithmetic shift
        return _encode_i_type(RISCVAssembler.OP_IMM, rd, 0b101, rs1, imm)
    
    @staticmethod
    def encode_lw(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_LOAD, rd, 0b010, rs1, imm)
    
    @staticmethod
    def encode_lh(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_LOAD, rd, 0b001, rs1, imm)
    
    @staticmethod
    def encode_lb(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_LOAD, rd, 0b000, rs1, imm)
    
    @staticmethod
    def encode_lhu(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_LOAD, rd, 0b101, rs1, imm)
    
    @staticmethod
    def encode_lbu(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_LOAD, rd, 0b100, rs1, imm)
    
    @staticmethod
    def encode_sw(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_s_type(RISCVAssembler.OP_STORE, 0b010, rs1, rs2, imm)
    
    @staticmethod
    def encode_sh(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_s_type(RISCVAssembler.OP_STORE, 0b001, rs1, rs2, imm)
    
    @staticmethod
    def encode_sb(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_s_type(RISCVAssembler.OP_STORE, 0b000, rs1, rs2, imm)
    
    @staticmethod
    def encode_beq(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b000, rs1, rs2, imm)
    
    @staticmethod
    def encode_bne(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b001, rs1, rs2, imm)
    
    @staticmethod
    def encode_blt(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b100, rs1, rs2, imm)
    
    @staticmethod
    def encode_bge(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b101, rs1, rs2, imm)
    
    @staticmethod
    def encode_bltu(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b110, rs1, rs2, imm)
    
    @staticmethod
    def encode_bgeu(rs1: int, rs2: int, imm: int) -> bytes:
        return _encode_b_type(RISCVAssembler.OP_BRANCH, 0b111, rs1, rs2, imm)
    
    @staticmethod
    def encode_jal(rd: int, imm: int) -> bytes:
        return _encode_j_type(RISCVAssembler.OP_JAL, rd, imm)
    
    @staticmethod
    def encode_jalr(rd: int, rs1: int, imm: int) -> bytes:
        return _encode_i_type(RISCVAssembler.OP_JALR, rd, 0b000, rs1, imm)
    
    @staticmethod
    def encode_lui(rd: int, imm: int) -> bytes:
        return _encode_u_type(RISCVAssembler.OP_LUI, rd, imm)
    
    @staticmethod
    def encode_auipc(rd: int, imm: int) -> bytes:
        return _encode_u_type(RISCVAssembler.OP_AUIPC, rd, imm)
    
    @staticmethod
    def encode_nop() -> bytes:
        """NOP is encoded as ADDI x0, x0, 0"""
        return RISCVAssembler.encode_addi(0, 0, 0)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class EnvConfig:
    """Configuration for the RISC-V environment."""
    max_steps: int = 100
    exit_address: Optional[int] = None  # If set, episode ends when PC reaches this
    randomize_memory: bool = True
    memory_window_size: int = MEMORY_WINDOW_SIZE
    seed: Optional[int] = None


@dataclass 
class Observation:
    """
    Observation from the RISC-V environment.
    
    Contains:
    - registers: 32 register values (int32)
    - pc: Program counter
    - pc_window: Memory around PC (±32 bytes)
    - sp_window: Memory around SP (±32 bytes)  
    - pointer_windows: Memory around registers a0, a1, s0 (3 x 64 bytes)
    """
    registers: np.ndarray  # Shape: (32,), dtype: int32
    pc: int
    pc_window: np.ndarray  # Shape: (64,), dtype: uint8
    sp_window: np.ndarray  # Shape: (64,), dtype: uint8
    pointer_windows: np.ndarray  # Shape: (3, 64), dtype: uint8
    
    def to_dict(self) -> Dict[str, np.ndarray]:
        """Convert to dictionary format for batching."""
        return {
            "registers": self.registers,
            "pc": np.array([self.pc], dtype=np.int32),
            "pc_window": self.pc_window,
            "sp_window": self.sp_window,
            "pointer_windows": self.pointer_windows,
        }


@dataclass
class Action:
    """
    Action in the RISC-V environment.
    
    Fixed-length token format: [opcode, rd, rs1, rs2_or_imm]
    - opcode: Opcode enum value
    - rd: Destination register (0-31)
    - rs1: Source register 1 (0-31)
    - rs2_or_imm: Source register 2 OR immediate value
    """
    opcode: int
    rd: int = 0
    rs1: int = 0
    rs2_or_imm: int = 0
    
    def to_tokens(self) -> np.ndarray:
        """Convert to token array."""
        return np.array([self.opcode, self.rd, self.rs1, self.rs2_or_imm], dtype=np.int32)
    
    @classmethod
    def from_tokens(cls, tokens: np.ndarray) -> "Action":
        """Create from token array."""
        return cls(
            opcode=int(tokens[0]),
            rd=int(tokens[1]),
            rs1=int(tokens[2]),
            rs2_or_imm=int(tokens[3]),
        )
    
    def to_bytes(self) -> Optional[bytes]:
        """
        Encode action directly to RISC-V machine code bytes.
        
        Returns:
            4 bytes of machine code, or None if encoding fails
        """
        try:
            op = Opcode(self.opcode)
        except ValueError:
            return None
        
        # Clamp register values to valid range
        rd = self.rd % NUM_REGISTERS
        rs1 = self.rs1 % NUM_REGISTERS
        rs2 = self.rs2_or_imm % NUM_REGISTERS
        
        # Clamp immediate to valid range for I-type
        imm = self.rs2_or_imm
        if imm > IMM_MAX:
            imm = IMM_MAX
        elif imm < IMM_MIN:
            imm = IMM_MIN
        
        asm = RISCVAssembler
        
        try:
            if op == Opcode.ADD:
                return asm.encode_add(rd, rs1, rs2)
            elif op == Opcode.SUB:
                return asm.encode_sub(rd, rs1, rs2)
            elif op == Opcode.AND:
                return asm.encode_and(rd, rs1, rs2)
            elif op == Opcode.OR:
                return asm.encode_or(rd, rs1, rs2)
            elif op == Opcode.XOR:
                return asm.encode_xor(rd, rs1, rs2)
            elif op == Opcode.SLL:
                return asm.encode_sll(rd, rs1, rs2)
            elif op == Opcode.SRL:
                return asm.encode_srl(rd, rs1, rs2)
            elif op == Opcode.SRA:
                return asm.encode_sra(rd, rs1, rs2)
            elif op == Opcode.SLT:
                return asm.encode_slt(rd, rs1, rs2)
            elif op == Opcode.SLTU:
                return asm.encode_sltu(rd, rs1, rs2)
            elif op == Opcode.ADDI:
                return asm.encode_addi(rd, rs1, imm)
            elif op == Opcode.ANDI:
                return asm.encode_andi(rd, rs1, imm)
            elif op == Opcode.ORI:
                return asm.encode_ori(rd, rs1, imm)
            elif op == Opcode.XORI:
                return asm.encode_xori(rd, rs1, imm)
            elif op == Opcode.SLTI:
                return asm.encode_slti(rd, rs1, imm)
            elif op == Opcode.SLTIU:
                return asm.encode_sltiu(rd, rs1, imm)
            elif op == Opcode.SLLI:
                shamt = abs(imm) % 32
                return asm.encode_slli(rd, rs1, shamt)
            elif op == Opcode.SRLI:
                shamt = abs(imm) % 32
                return asm.encode_srli(rd, rs1, shamt)
            elif op == Opcode.SRAI:
                shamt = abs(imm) % 32
                return asm.encode_srai(rd, rs1, shamt)
            elif op == Opcode.LW:
                # Align offset for word access
                aligned_imm = (imm // 4) * 4
                return asm.encode_lw(rd, rs1, aligned_imm)
            elif op == Opcode.LH:
                aligned_imm = (imm // 2) * 2
                return asm.encode_lh(rd, rs1, aligned_imm)
            elif op == Opcode.LB:
                return asm.encode_lb(rd, rs1, imm)
            elif op == Opcode.LHU:
                aligned_imm = (imm // 2) * 2
                return asm.encode_lhu(rd, rs1, aligned_imm)
            elif op == Opcode.LBU:
                return asm.encode_lbu(rd, rs1, imm)
            elif op == Opcode.SW:
                # For store: rs1 = base, rs2_or_imm encodes both rs2 and offset
                # We'll use rd as rs2 (source data) and rs2_or_imm as offset
                aligned_imm = (imm // 4) * 4
                return asm.encode_sw(rs1, rd, aligned_imm)
            elif op == Opcode.SH:
                aligned_imm = (imm // 2) * 2
                return asm.encode_sh(rs1, rd, aligned_imm)
            elif op == Opcode.SB:
                return asm.encode_sb(rs1, rd, imm)
            elif op == Opcode.BEQ:
                # Branch: rs1, rs2, offset. Use rd as rs2, rs2_or_imm as offset
                aligned_imm = (imm // 2) * 2
                return asm.encode_beq(rs1, rd, aligned_imm)
            elif op == Opcode.BNE:
                aligned_imm = (imm // 2) * 2
                return asm.encode_bne(rs1, rd, aligned_imm)
            elif op == Opcode.BLT:
                aligned_imm = (imm // 2) * 2
                return asm.encode_blt(rs1, rd, aligned_imm)
            elif op == Opcode.BGE:
                aligned_imm = (imm // 2) * 2
                return asm.encode_bge(rs1, rd, aligned_imm)
            elif op == Opcode.BLTU:
                aligned_imm = (imm // 2) * 2
                return asm.encode_bltu(rs1, rd, aligned_imm)
            elif op == Opcode.BGEU:
                aligned_imm = (imm // 2) * 2
                return asm.encode_bgeu(rs1, rd, aligned_imm)
            elif op == Opcode.JAL:
                aligned_imm = (imm // 2) * 2
                return asm.encode_jal(rd, aligned_imm)
            elif op == Opcode.JALR:
                return asm.encode_jalr(rd, rs1, imm)
            elif op == Opcode.LUI:
                # For LUI, immediate is the 20-bit value to place in upper bits
                # If user passes 0x20, result will be x[rd] = 0x20000 (0x20 << 12)
                upper_imm = imm & 0xFFFFF
                return asm.encode_lui(rd, upper_imm)
            elif op == Opcode.AUIPC:
                upper_imm = imm & 0xFFFFF
                return asm.encode_auipc(rd, upper_imm)
            elif op == Opcode.NOP:
                return asm.encode_nop()
            else:
                return None
        except Exception:
            return None
    
    def to_assembly_str(self) -> str:
        """Convert action to human-readable assembly string (for debugging)."""
        try:
            op = Opcode(self.opcode)
        except ValueError:
            return "invalid"
        
        rd = self.rd % NUM_REGISTERS
        rs1 = self.rs1 % NUM_REGISTERS
        rs2 = self.rs2_or_imm % NUM_REGISTERS
        imm = max(IMM_MIN, min(IMM_MAX, self.rs2_or_imm))
        
        if op == Opcode.NOP:
            return "nop"
        elif op in (Opcode.ADD, Opcode.SUB, Opcode.AND, Opcode.OR, Opcode.XOR,
                    Opcode.SLL, Opcode.SRL, Opcode.SRA, Opcode.SLT, Opcode.SLTU):
            return f"{op.name.lower()} x{rd}, x{rs1}, x{rs2}"
        elif op in (Opcode.ADDI, Opcode.ANDI, Opcode.ORI, Opcode.XORI, 
                    Opcode.SLTI, Opcode.SLTIU):
            return f"{op.name.lower()} x{rd}, x{rs1}, {imm}"
        elif op in (Opcode.SLLI, Opcode.SRLI, Opcode.SRAI):
            shamt = abs(imm) % 32
            return f"{op.name.lower()} x{rd}, x{rs1}, {shamt}"
        elif op in (Opcode.LW, Opcode.LH, Opcode.LB, Opcode.LHU, Opcode.LBU):
            return f"{op.name.lower()} x{rd}, {imm}(x{rs1})"
        elif op in (Opcode.SW, Opcode.SH, Opcode.SB):
            return f"{op.name.lower()} x{rd}, {imm}(x{rs1})"
        elif op in (Opcode.BEQ, Opcode.BNE, Opcode.BLT, Opcode.BGE, 
                    Opcode.BLTU, Opcode.BGEU):
            return f"{op.name.lower()} x{rs1}, x{rd}, {imm}"
        elif op == Opcode.JAL:
            return f"jal x{rd}, {imm}"
        elif op == Opcode.JALR:
            return f"jalr x{rd}, x{rs1}, {imm}"
        elif op in (Opcode.LUI, Opcode.AUIPC):
            upper = imm & 0xFFFFF
            return f"{op.name.lower()} x{rd}, {upper}"
        else:
            return "unknown"


@dataclass
class StepResult:
    """Result of taking a step in the environment."""
    observation: Observation
    reward: float
    done: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Environment
# ============================================================================

class RISCVEnv:
    """
    RISC-V 32-bit emulation environment.
    
    Provides a Gymnasium-like interface for executing RISC-V assembly
    and observing CPU state transitions.
    """
    
    def __init__(self, config: Optional[EnvConfig] = None):
        self.config = config or EnvConfig()
        self._rng = np.random.default_rng(self.config.seed)
        
        # Initialize Unicorn emulator
        self._uc: Optional[Uc] = None
        self._step_count = 0
        self._last_instruction_failed = False
        
        # Initialize the emulator
        self._init_emulator()
    
    def _init_emulator(self) -> None:
        """Initialize the Unicorn emulator with memory regions."""
        self._uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
        
        # Map memory regions
        self._uc.mem_map(TEXT_BASE, TEXT_SIZE)
        self._uc.mem_map(DATA_BASE, DATA_SIZE)
        self._uc.mem_map(STACK_BASE, STACK_SIZE)
        self._uc.mem_map(HEAP_BASE, HEAP_SIZE)
    
    def _randomize_memory(self) -> None:
        """Fill stack and heap with random garbage to prevent overfitting."""
        if not self.config.randomize_memory:
            return
        
        assert self._uc is not None
        stack_garbage = self._rng.integers(0, 256, size=STACK_SIZE, dtype=np.uint8)
        heap_garbage = self._rng.integers(0, 256, size=HEAP_SIZE, dtype=np.uint8)
        
        self._uc.mem_write(STACK_BASE, bytes(stack_garbage))
        self._uc.mem_write(HEAP_BASE, bytes(heap_garbage))
    
    def _read_registers(self) -> np.ndarray:
        """Read all 32 general-purpose registers."""
        assert self._uc is not None
        regs = np.zeros(32, dtype=np.int32)
        for i, reg in enumerate(RISCV_REGS):
            val = self._uc.reg_read(reg)
            # Convert to signed 32-bit
            if val >= 0x80000000:
                val -= 0x100000000
            regs[i] = val
        return regs
    
    def _read_memory_window(self, address: int, size: int = MEMORY_WINDOW_SIZE) -> np.ndarray:
        """Read a window of memory centered around an address."""
        assert self._uc is not None
        # Convert numpy types to Python int for unicorn compatibility
        address = int(address)
        half_size = size // 2
        start = address - half_size
        
        # Create output buffer
        window = np.zeros(size, dtype=np.uint8)
        
        # Calculate valid read range
        for region_base, region_size in [
            (TEXT_BASE, TEXT_SIZE),
            (DATA_BASE, DATA_SIZE),
            (STACK_BASE, STACK_SIZE),
            (HEAP_BASE, HEAP_SIZE),
        ]:
            region_end = region_base + region_size
            
            # Check if our window overlaps this region
            read_start = max(start, region_base)
            read_end = min(start + size, region_end)
            
            if read_start < read_end:
                try:
                    data = self._uc.mem_read(read_start, read_end - read_start)
                    # Calculate where to put this in our window
                    window_offset = read_start - start
                    window[window_offset:window_offset + len(data)] = list(data)
                except UcError:
                    pass  # Memory not readable
        
        return window
    
    def _get_observation(self) -> Observation:
        """Get current observation of CPU state."""
        assert self._uc is not None
        registers = self._read_registers()
        pc = self._uc.reg_read(UC_RISCV_REG_PC)
        sp = int(registers[2])  # x2 is the stack pointer, convert to Python int
        
        # Read memory windows
        pc_window = self._read_memory_window(pc)
        sp_window = self._read_memory_window(sp)
        
        # Read pointer register windows (a0, a1, s0)
        pointer_windows = np.zeros((NUM_POINTER_REGS, MEMORY_WINDOW_SIZE), dtype=np.uint8)
        for i, reg_idx in enumerate(POINTER_REG_INDICES):
            addr = int(registers[reg_idx])  # Convert to Python int to avoid overflow
            # Convert back to unsigned for address
            if addr < 0:
                addr += 0x100000000
            pointer_windows[i] = self._read_memory_window(addr)
        
        return Observation(
            registers=registers,
            pc=pc,
            pc_window=pc_window,
            sp_window=sp_window,
            pointer_windows=pointer_windows,
        )
    
    def reset(self, seed: Optional[int] = None) -> Observation:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Optional random seed
            
        Returns:
            Initial observation
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        
        # Reinitialize emulator
        self._init_emulator()
        
        assert self._uc is not None
        
        # Randomize stack/heap
        self._randomize_memory()
        
        # Clear all registers
        for reg in RISCV_REGS:
            self._uc.reg_write(reg, 0)
        
        # Set PC to TEXT start
        self._uc.reg_write(UC_RISCV_REG_PC, TEXT_BASE)
        
        # Set SP to top of stack (grows down)
        self._uc.reg_write(UC_RISCV_REG_X2, STACK_BASE + STACK_SIZE - 4)
        
        # Reset step counter
        self._step_count = 0
        self._last_instruction_failed = False
        
        return self._get_observation()
    
    def step(self, action: Action) -> StepResult:
        """
        Execute one instruction and return the result.
        
        Args:
            action: Action to execute
            
        Returns:
            StepResult containing observation, reward, done flag, and info
        """
        assert self._uc is not None
        self._step_count += 1
        info: Dict[str, Any] = {"step": self._step_count}
        
        # Convert action to assembly string (for debugging)
        info["assembly"] = action.to_assembly_str()
        
        # Encode action to bytes
        instruction_bytes = action.to_bytes()
        
        if instruction_bytes is None:
            # Encoding failed
            self._last_instruction_failed = True
            info["error"] = "encoding_failed"
            return StepResult(
                observation=self._get_observation(),
                reward=-1.0,
                done=False,
                truncated=False,
                info=info,
            )
        
        info["bytes"] = instruction_bytes.hex()
        
        # Get current PC and write instruction
        pc = self._uc.reg_read(UC_RISCV_REG_PC)
        
        # Check if we have room in TEXT segment
        if pc + len(instruction_bytes) > TEXT_BASE + TEXT_SIZE:
            info["error"] = "text_segment_full"
            return StepResult(
                observation=self._get_observation(),
                reward=-1.0,
                done=True,
                truncated=True,
                info=info,
            )
        
        # Write instruction to TEXT at current PC
        try:
            self._uc.mem_write(pc, instruction_bytes)
        except UcError as e:
            info["error"] = f"mem_write_failed: {e}"
            return StepResult(
                observation=self._get_observation(),
                reward=-1.0,
                done=True,
                truncated=False,
                info=info,
            )
        
        # Execute one instruction
        try:
            self._uc.emu_start(pc, pc + len(instruction_bytes), count=1)
            self._last_instruction_failed = False
        except UcError as e:
            self._last_instruction_failed = True
            info["error"] = f"execution_failed: {e}"
            return StepResult(
                observation=self._get_observation(),
                reward=-1.0,
                done=True,
                truncated=False,
                info=info,
            )
        
        # Get new observation
        obs = self._get_observation()
        
        # Check termination conditions
        done = False
        truncated = False
        
        # Check max steps
        if self._step_count >= self.config.max_steps:
            truncated = True
            
        # Check exit address
        if self.config.exit_address is not None and obs.pc == self.config.exit_address:
            done = True
            info["reached_exit"] = True
        
        # Default reward is 0 for successful execution
        # Reward shaping will be done by the training loop
        reward = 0.0
        
        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            truncated=truncated,
            info=info,
        )
    
    def get_state(self) -> Dict[str, Any]:
        """Get full CPU state for comparison/debugging."""
        obs = self._get_observation()
        return {
            "registers": obs.registers.copy(),
            "pc": obs.pc,
            "step_count": self._step_count,
        }
    
    def close(self) -> None:
        """Clean up resources."""
        self._uc = None


def create_env(config: Optional[EnvConfig] = None) -> RISCVEnv:
    """Factory function to create a RISC-V environment."""
    return RISCVEnv(config)
