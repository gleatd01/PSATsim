"""ISA definitions, per-opcode Wattch energy parameters, and trace parsing."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import random


@dataclass(frozen=True)
class OpcodeSpec:
    """Architectural and power characteristics of an instruction opcode."""

    name: str
    # Logical op class used to map onto Simple / Standard / Complex EUs
    op_class: str  # IAdd, IMult, IDiv, FPAdd, FPMult, FPDiv, FPSqrt, Branch, Load, Store
    pipeline_stages: int
    exec_latency: int
    base_energy_nj: float  # Per-execution functional unit energy (nJ) at 350 nm, 2.5V
    is_memory: bool = False
    is_store: bool = False
    is_branch: bool = False


# Per-opcode specifications modeled after SimpleScalar PISA / MIPS ISA in PSATSim isa.xml
ISA_TABLE: dict[str, OpcodeSpec] = {
    # Integer ALU (1-stage, 1-cycle)
    "add": OpcodeSpec("add", "IAdd", 1, 1, 0.25),
    "addi": OpcodeSpec("addi", "IAdd", 1, 1, 0.24),
    "addiu": OpcodeSpec("addiu", "IAdd", 1, 1, 0.24),
    "addu": OpcodeSpec("addu", "IAdd", 1, 1, 0.25),
    "sub": OpcodeSpec("sub", "IAdd", 1, 1, 0.26),
    "subu": OpcodeSpec("subu", "IAdd", 1, 1, 0.26),
    "sll": OpcodeSpec("sll", "IAdd", 1, 1, 0.19),
    "sllv": OpcodeSpec("sllv", "IAdd", 1, 1, 0.19),
    "srl": OpcodeSpec("srl", "IAdd", 1, 1, 0.19),
    "srlv": OpcodeSpec("srlv", "IAdd", 1, 1, 0.19),
    "sra": OpcodeSpec("sra", "IAdd", 1, 1, 0.20),
    "srav": OpcodeSpec("srav", "IAdd", 1, 1, 0.20),
    "slt": OpcodeSpec("slt", "IAdd", 1, 1, 0.23),
    "slti": OpcodeSpec("slti", "IAdd", 1, 1, 0.23),
    "sltu": OpcodeSpec("sltu", "IAdd", 1, 1, 0.23),
    "sltiu": OpcodeSpec("sltiu", "IAdd", 1, 1, 0.23),
    "and": OpcodeSpec("and", "IAdd", 1, 1, 0.18),
    "andi": OpcodeSpec("andi", "IAdd", 1, 1, 0.18),
    "or": OpcodeSpec("or", "IAdd", 1, 1, 0.18),
    "ori": OpcodeSpec("ori", "IAdd", 1, 1, 0.18),
    "xor": OpcodeSpec("xor", "IAdd", 1, 1, 0.20),
    "xori": OpcodeSpec("xori", "IAdd", 1, 1, 0.20),
    "nor": OpcodeSpec("nor", "IAdd", 1, 1, 0.18),
    "lui": OpcodeSpec("lui", "IAdd", 1, 1, 0.16),
    "mfc1": OpcodeSpec("mfc1", "IAdd", 1, 1, 0.24),
    "dmfc1": OpcodeSpec("dmfc1", "IAdd", 1, 1, 0.24),
    "mtc1": OpcodeSpec("mtc1", "IAdd", 1, 1, 0.20),
    "dmtc1": OpcodeSpec("dmtc1", "IAdd", 1, 1, 0.20),
    "syscall": OpcodeSpec("syscall", "IAdd", 1, 1, 0.24),
    "nop": OpcodeSpec("nop", "IAdd", 1, 1, 0.05),
    # Integer Multiply / Divide
    "mult": OpcodeSpec("mult", "IMult", 2, 3, 0.72),
    "multu": OpcodeSpec("multu", "IMult", 2, 3, 0.72),
    "div": OpcodeSpec("div", "IDiv", 2, 6, 0.95),
    "divu": OpcodeSpec("divu", "IDiv", 2, 6, 0.95),
    "mflo": OpcodeSpec("mflo", "IAdd", 1, 1, 0.16),
    "mfhi": OpcodeSpec("mfhi", "IAdd", 1, 1, 0.16),
    # Floating Point
    "add.d": OpcodeSpec("add.d", "FPAdd", 3, 3, 0.85),
    "sub.d": OpcodeSpec("sub.d", "FPAdd", 3, 3, 0.88),
    "add.s": OpcodeSpec("add.s", "FPAdd", 3, 3, 0.65),
    "sub.s": OpcodeSpec("sub.s", "FPAdd", 3, 3, 0.67),
    "mul.d": OpcodeSpec("mul.d", "FPMult", 3, 4, 1.15),
    "mul.s": OpcodeSpec("mul.s", "FPMult", 3, 3, 0.92),
    "div.d": OpcodeSpec("div.d", "FPDiv", 3, 6, 1.45),
    "div.s": OpcodeSpec("div.s", "FPDiv", 3, 5, 1.20),
    "sqrt.d": OpcodeSpec("sqrt.d", "FPSqrt", 3, 10, 1.65),
    "c.lt.d": OpcodeSpec("c.lt.d", "FPAdd", 2, 2, 0.45),
    "c.eq.d": OpcodeSpec("c.eq.d", "FPAdd", 2, 2, 0.45),
    "c.le.d": OpcodeSpec("c.le.d", "FPAdd", 2, 2, 0.45),
    "mov.d": OpcodeSpec("mov.d", "FPAdd", 1, 1, 0.30),
    "neg.d": OpcodeSpec("neg.d", "FPAdd", 1, 1, 0.30),
    "cvt.s.d": OpcodeSpec("cvt.s.d", "FPAdd", 1, 1, 0.30),
    "cvt.s.w": OpcodeSpec("cvt.s.w", "FPAdd", 1, 1, 0.30),
    "cvt.d.s": OpcodeSpec("cvt.d.s", "FPAdd", 1, 1, 0.30),
    "cvt.d.w": OpcodeSpec("cvt.d.w", "FPAdd", 1, 1, 0.30),
    "cvt.w.d": OpcodeSpec("cvt.w.d", "FPAdd", 1, 1, 0.30),
    # Branch
    "beq": OpcodeSpec("beq", "Branch", 1, 1, 0.28, is_branch=True),
    "bne": OpcodeSpec("bne", "Branch", 1, 1, 0.28, is_branch=True),
    "bgtz": OpcodeSpec("bgtz", "Branch", 1, 1, 0.26, is_branch=True),
    "blez": OpcodeSpec("blez", "Branch", 1, 1, 0.26, is_branch=True),
    "bltz": OpcodeSpec("bltz", "Branch", 1, 1, 0.26, is_branch=True),
    "bgez": OpcodeSpec("bgez", "Branch", 1, 1, 0.26, is_branch=True),
    "bc1t": OpcodeSpec("bc1t", "Branch", 1, 1, 0.24, is_branch=True),
    "bc1f": OpcodeSpec("bc1f", "Branch", 1, 1, 0.24, is_branch=True),
    "j": OpcodeSpec("j", "Branch", 1, 1, 0.20, is_branch=True),
    "jr": OpcodeSpec("jr", "Branch", 1, 1, 0.22, is_branch=True),
    "jal": OpcodeSpec("jal", "Branch", 1, 1, 0.24, is_branch=True),
    "jalr": OpcodeSpec("jalr", "Branch", 1, 1, 0.24, is_branch=True),
    # Memory Loads & Stores (2 pipeline stages: AGEN + Cache Access in final stage)
    "lw": OpcodeSpec("lw", "Load", 2, 2, 0.42, is_memory=True, is_store=False),
    "lh": OpcodeSpec("lh", "Load", 2, 2, 0.40, is_memory=True, is_store=False),
    "lhu": OpcodeSpec("lhu", "Load", 2, 2, 0.40, is_memory=True, is_store=False),
    "lb": OpcodeSpec("lb", "Load", 2, 2, 0.38, is_memory=True, is_store=False),
    "lbu": OpcodeSpec("lbu", "Load", 2, 2, 0.38, is_memory=True, is_store=False),
    "l.d": OpcodeSpec("l.d", "Load", 2, 2, 0.50, is_memory=True, is_store=False),
    "l.s": OpcodeSpec("l.s", "Load", 2, 2, 0.44, is_memory=True, is_store=False),
    "sw": OpcodeSpec("sw", "Store", 2, 2, 0.44, is_memory=True, is_store=True),
    "sh": OpcodeSpec("sh", "Store", 2, 2, 0.42, is_memory=True, is_store=True),
    "sb": OpcodeSpec("sb", "Store", 2, 2, 0.40, is_memory=True, is_store=True),
    "s.d": OpcodeSpec("s.d", "Store", 2, 2, 0.52, is_memory=True, is_store=True),
    "s.s": OpcodeSpec("s.s", "Store", 2, 2, 0.46, is_memory=True, is_store=True),
}


def get_opcode_spec(opcode: str) -> OpcodeSpec:
    """Return OpcodeSpec for an opcode string, falling back to generic IAdd."""
    key = opcode.strip().lower()
    if key in ISA_TABLE:
        return ISA_TABLE[key]
    return OpcodeSpec(key, "IAdd", 1, 1, 0.24)


def unit_type_for_op(op_class: str, eu_architecture: str) -> str:
    """Map an instruction's op_class to the matching execution unit type."""
    if eu_architecture == "Simple":
        if op_class == "Branch":
            return "Branch"
        if op_class in ("Load", "Store"):
            return "Memory"
        return "ALU"

    if eu_architecture == "Complex":
        return op_class

    # Standard
    if op_class in ("IAdd", "IMult", "IDiv"):
        return "Integer"
    if op_class in ("FPAdd", "FPMult", "FPDiv", "FPSqrt"):
        return "Floating"
    if op_class == "Branch":
        return "Branch"
    return "Memory"


def eu_pipeline_stages(unit_type: str) -> int:
    """Visible pipeline depth for each execution unit type in the UI."""
    if unit_type in ("Floating", "FPAdd", "FPMult", "FPDiv", "FPSqrt"):
        return 3
    if unit_type in ("Memory", "Load", "Store", "IMult", "IDiv"):
        return 2
    if unit_type == "ALU":
        return 3
    return 1  # Integer, IAdd, Branch


@dataclass(frozen=True)
class TraceInstruction:
    """A single decoded instruction record from a trace file."""

    opcode: str
    dest: str | None  # e.g. "R4", "F0", "HI_LO", "FCC", or None (branches/stores)
    src1: str | None  # e.g. "R2", "F2", "IMM", or None
    src2: str | None  # e.g. "R9", "IMM", or None


def is_real_register(reg: str | None) -> bool:
    """Return True if operand refers to an architectural register that can carry dependencies."""
    if not reg:
        return False
    r = reg.upper()
    if r in ("IMM", "NONE", "-", "R0"):
        return False
    return r.startswith("R") or r.startswith("F") or r in ("HI_LO", "FCC")


def _normalize_operand(token: str | None) -> str | None:
    """Normalize register/immediate tokens from text .tra files."""
    if not token or token == "-":
        return None
    t = token.strip().upper().lstrip("$")
    if not t or t in ("NONE", "-"):
        return None
    if t.startswith("R") and t[1:].isdigit():
        return t
    if t.startswith("F") and t[1:].isdigit():
        return t
    if t in ("HI_LO", "HI", "LO"):
        return "HI_LO"
    if t == "FCC":
        return "FCC"
    if t == "IMM":
        return "IMM"
    # Numeric literal or hex offset -> IMM
    if t.lstrip("-+").isdigit() or t.startswith("0X"):
        return "IMM"
    return t


def parse_trace_bytes(raw_bytes: bytes, filename: str = "") -> list[TraceInstruction]:
    """Parse raw bytes of a .tra or .tra.gz file into TraceInstruction records.

    Supports both:
    1. Official PSATSim / SimpleScalar trace format:
         4368616 beq r2,r0,136
         4367272 sw r17,20(r29)
         4367336 lw r20,12(r17)
    2. Simple 4-column text format:
         opcode dest src1 src2  ('-' = unused)
    Automatically decompresses gzip (.gz) payloads.
    """
    if raw_bytes[:2] == b"\x1f\x8b" or filename.lower().endswith(".gz"):
        raw_bytes = gzip.decompress(raw_bytes)
    if b"\x00" in raw_bytes[:512]:
        raise ValueError(
            "Binary .tra format detected. Please provide a text-format .tra or .tra.gz file."
        )
    text = raw_bytes.decode("utf-8", errors="replace")

    instructions: list[TraceInstruction] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").replace("(", " ").replace(")", " ").split()
        if not parts:
            continue

        # Official PSATSim format starts with a decimal or hex PC address
        is_official_pc = (parts[0].isdigit() or parts[0].lower().startswith("0x")) and len(parts) > 1
        if is_official_pc:
            parts = parts[1:]

        opcode = parts[0].lower()
        ops = parts[1:]

        if is_official_pc:
            spec = get_opcode_spec(opcode)
            if spec.is_store:
                dest = None
                src1 = _normalize_operand(ops[0]) if len(ops) > 0 else None
                src2 = _normalize_operand(ops[2]) if len(ops) > 2 else (_normalize_operand(ops[1]) if len(ops) > 1 else None)
            elif spec.is_branch:
                if opcode == "jalr":
                    dest = _normalize_operand(ops[0]) if len(ops) > 0 else None
                    src1 = _normalize_operand(ops[1]) if len(ops) > 1 else None
                    src2 = None
                elif opcode in ("bc1t", "bc1f"):
                    dest = None
                    src1 = "FCC"
                    src2 = "IMM"
                elif opcode in ("j", "jal"):
                    dest = None
                    src1 = "IMM"
                    src2 = None
                elif opcode == "jr":
                    dest = None
                    src1 = _normalize_operand(ops[0]) if len(ops) > 0 else None
                    src2 = None
                else:
                    dest = None
                    src1 = _normalize_operand(ops[0]) if len(ops) > 0 else None
                    src2 = _normalize_operand(ops[1]) if len(ops) > 1 else None
            elif opcode in ("mult", "multu", "div", "divu"):
                dest = "HI_LO"
                src1 = _normalize_operand(ops[0]) if len(ops) > 0 else None
                src2 = _normalize_operand(ops[1]) if len(ops) > 1 else None
            elif opcode in ("mflo", "mfhi"):
                dest = _normalize_operand(ops[0]) if len(ops) > 0 else None
                src1 = "HI_LO"
                src2 = None
            elif opcode in ("c.eq.d", "c.lt.d", "c.le.d"):
                dest = "FCC"
                src1 = _normalize_operand(ops[0]) if len(ops) > 0 else None
                src2 = _normalize_operand(ops[1]) if len(ops) > 1 else None
            elif opcode in ("nop", "syscall"):
                dest, src1, src2 = None, None, None
            else:
                dest = _normalize_operand(ops[0]) if len(ops) > 0 else None
                src1 = _normalize_operand(ops[1]) if len(ops) > 1 else None
                src2 = _normalize_operand(ops[2]) if len(ops) > 2 else None
        else:
            dest = _normalize_operand(ops[0]) if len(ops) > 0 else None
            src1 = _normalize_operand(ops[1]) if len(ops) > 1 else None
            src2 = _normalize_operand(ops[2]) if len(ops) > 2 else None

        if dest == "R0":
            dest = None
        instructions.append(TraceInstruction(opcode=opcode, dest=dest, src1=src1, src2=src2))
    return instructions


def parse_trace_file(path: str | Path) -> list[TraceInstruction]:
    """Parse a PSATSim .tra or .tra.gz file from disk."""
    p = Path(path)
    return parse_trace_bytes(p.read_bytes(), filename=p.name)


def write_trace_file(path: str | Path, instructions: list[TraceInstruction], header: str = "") -> None:
    """Write TraceInstruction list to a readable .tra file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if header:
            for line in header.strip().splitlines():
                f.write(f"# {line}\n")
        f.write("# Format: opcode dest src1 src2  ('-' = unused)\n")
        for ins in instructions:
            d = ins.dest or "-"
            s1 = ins.src1 or "-"
            s2 = ins.src2 or "-"
            f.write(f"{ins.opcode:<7} {d:<5} {s1:<5} {s2}\n")


def generate_sample_traces(traces_dir: str | Path) -> dict[str, Path]:
    """Discover bundled .tra / .tra.gz trace files, generating fallbacks only if empty."""
    traces_path = Path(traces_dir)
    if traces_path.exists():
        existing = sorted(
            list(traces_path.glob("*.tra.gz")) + list(traces_path.glob("*.tra")),
            key=lambda p: p.name,
        )
        if existing:
            return {p.name: p for p in existing}

    traces_path.mkdir(parents=True, exist_ok=True)
    created: dict[str, Path] = {}

    # 1. compress.tra — Mixed integer, FP, memory, and branches (matches Fig. 2 & 3 mix!)
    compress_path = traces_path / "compress.tra"
    if not compress_path.exists():
        rng = random.Random(101)
        insns: list[TraceInstruction] = []
        # Seed with a recognizable block inspired by Fig. 2
        seed_block = [
            TraceInstruction("l.d", "F0", "IMM", "R10"),
            TraceInstruction("l.d", "F2", "IMM", "R2"),
            TraceInstruction("sub.d", "F0", "F0", "F2"),
            TraceInstruction("addiu", "R4", "R4", "IMM"),
            TraceInstruction("sll", "R2", "R9", "IMM"),
            TraceInstruction("addu", "R2", "R2", "R13"),
            TraceInstruction("div.d", "F2", "F2", "F0"),
            TraceInstruction("addiu", "R9", "R9", "IMM"),
            TraceInstruction("addu", "R8", "R8", "IMM"),
            TraceInstruction("addiu", "R10", "R10", "IMM"),
            TraceInstruction("s.d", None, "F2", "R2"),
            TraceInstruction("bgtz", None, "R8", "IMM"),
            TraceInstruction("addiu", "R6", "R8", "IMM"),
            TraceInstruction("slti", "R2", "R6", "IMM"),
            TraceInstruction("beq", None, "R2", "R0"),
            TraceInstruction("sll", "R2", "R9", "IMM"),
            TraceInstruction("addu", "R5", "R2", "R13"),
            TraceInstruction("slt", "R2", "R6", "IMM"),
            TraceInstruction("mul.d", "F4", "F0", "F2"),
            TraceInstruction("addiu", "R3", "R4", "IMM"),
            TraceInstruction("lw", "R17", "IMM", "R29"),
            TraceInstruction("sw", None, "R17", "R29"),
            TraceInstruction("bne", None, "R2", "R0"),
        ]
        insns.extend(seed_block)
        int_regs = [f"R{i}" for i in range(2, 16)]
        fp_regs = [f"F{i}" for i in range(0, 12, 2)]
        for _ in range(480):
            roll = rng.random()
            if roll < 0.42:
                op = rng.choice(["addiu", "addu", "subu", "sll", "srl", "slt", "slti", "andi", "ori"])
                d = rng.choice(int_regs)
                s1 = rng.choice(int_regs)
                s2 = "IMM" if op in ("addiu", "sll", "srl", "slti", "andi", "ori") else rng.choice(int_regs)
                insns.append(TraceInstruction(op, d, s1, s2))
            elif roll < 0.62:
                op = rng.choice(["add.d", "sub.d", "mul.d", "div.d"])
                d = rng.choice(fp_regs)
                s1 = rng.choice(fp_regs)
                s2 = rng.choice(fp_regs)
                insns.append(TraceInstruction(op, d, s1, s2))
            elif roll < 0.84:
                op = rng.choice(["lw", "l.d", "sw", "s.d", "lhu"])
                base = rng.choice(["R2", "R4", "R10", "R29"])
                if op in ("lw", "lhu"):
                    insns.append(TraceInstruction(op, rng.choice(int_regs), "IMM", base))
                elif op == "l.d":
                    insns.append(TraceInstruction(op, rng.choice(fp_regs), "IMM", base))
                elif op == "sw":
                    insns.append(TraceInstruction(op, None, rng.choice(int_regs), base))
                else:
                    insns.append(TraceInstruction(op, None, rng.choice(fp_regs), base))
            else:
                op = rng.choice(["beq", "bne", "bgtz", "blez"])
                s1 = rng.choice(int_regs)
                s2 = "R0" if op in ("beq", "bne") else "IMM"
                insns.append(TraceInstruction(op, None, s1, s2))
        write_trace_file(
            compress_path,
            insns,
            "PSATSim sample trace: compress.tra (mixed integer, FP, memory, and branches)",
        )
    created["compress.tra"] = compress_path

    # 2. ijpeg.tra — JPEG image decoding workload (IDCT integer butterflies, shifts, block loads/stores)
    ijpeg_path = traces_path / "ijpeg.tra"
    if not ijpeg_path.exists():
        rng = random.Random(202)
        insns = []
        # 8x8 IDCT butterfly + dequantization + YCbCr->RGB color conversion blocks
        for _ in range(28):
            insns.extend(
                [
                    # Load quantized DCT coefficients & quantization table entries
                    TraceInstruction("lh", "R2", "IMM", "R4"),
                    TraceInstruction("lh", "R3", "IMM", "R5"),
                    TraceInstruction("mult", "HI_LO", "R2", "R3"),
                    TraceInstruction("mflo", "R6", "HI_LO", None),
                    TraceInstruction("lh", "R7", "IMM", "R4"),
                    TraceInstruction("lh", "R8", "IMM", "R5"),
                    TraceInstruction("mult", "HI_LO", "R7", "R8"),
                    TraceInstruction("mflo", "R9", "HI_LO", None),
                    # IDCT butterfly add/sub & fixed-point shifts
                    TraceInstruction("addu", "R10", "R6", "R9"),
                    TraceInstruction("subu", "R11", "R6", "R9"),
                    TraceInstruction("sra", "R10", "R10", "IMM"),
                    TraceInstruction("sra", "R11", "R11", "IMM"),
                    # Clamp to [0, 255] with range check branches
                    TraceInstruction("slti", "R12", "R10", "IMM"),
                    TraceInstruction("bne", None, "R12", "R0"),
                    TraceInstruction("andi", "R10", "R10", "IMM"),
                    TraceInstruction("andi", "R11", "R11", "IMM"),
                    # Store decoded pixel bytes & advance block pointers
                    TraceInstruction("sb", None, "R10", "R6"),
                    TraceInstruction("sb", None, "R11", "R6"),
                    TraceInstruction("addiu", "R4", "R4", "IMM"),
                    TraceInstruction("addiu", "R5", "R5", "IMM"),
                    TraceInstruction("addiu", "R13", "R13", "IMM"),
                    TraceInstruction("bne", None, "R13", "R0"),
                ]
            )
            # Occasional Huffman bit-buffer refill / color-space FP scaling
            if rng.random() < 0.35:
                insns.extend(
                    [
                        TraceInstruction("lbu", "R14", "IMM", "R29"),
                        TraceInstruction("sll", "R15", "R15", "IMM"),
                        TraceInstruction("or", "R15", "R15", "R14"),
                        TraceInstruction("bgtz", None, "R15", "IMM"),
                    ]
                )
        write_trace_file(
            ijpeg_path,
            insns,
            "PSATSim sample trace: ijpeg.tra (JPEG image decoding: IDCT, shifts, pixel block loads/stores)",
        )
    created["ijpeg.tra"] = ijpeg_path

    # 3. fp_kernel.tra — Scientific floating-point dot product / stencil loop
    fp_path = traces_path / "fp_kernel.tra"
    if not fp_path.exists():
        insns = []
        for _ in range(35):
            insns.extend(
                [
                    TraceInstruction("l.d", "F0", "IMM", "R4"),
                    TraceInstruction("l.d", "F2", "IMM", "R5"),
                    TraceInstruction("mul.d", "F4", "F0", "F2"),
                    TraceInstruction("add.d", "F6", "F6", "F4"),
                    TraceInstruction("l.d", "F8", "IMM", "R4"),
                    TraceInstruction("l.d", "F10", "IMM", "R5"),
                    TraceInstruction("mul.d", "F12", "F8", "F10"),
                    TraceInstruction("sub.d", "F14", "F12", "F6"),
                    TraceInstruction("div.d", "F2", "F14", "F0"),
                    TraceInstruction("s.d", None, "F2", "R6"),
                    TraceInstruction("addiu", "R4", "R4", "IMM"),
                    TraceInstruction("addiu", "R5", "R5", "IMM"),
                    TraceInstruction("addiu", "R6", "R6", "IMM"),
                    TraceInstruction("addiu", "R7", "R7", "IMM"),
                    TraceInstruction("bne", None, "R7", "R0"),
                ]
            )
        write_trace_file(fp_path, insns, "PSATSim sample trace: fp_kernel.tra (scientific FP loop)")
    created["fp_kernel.tra"] = fp_path

    # 3. branch_heavy.tra — Control-flow intensive integer code (great for viewing misspeculation!)
    br_path = traces_path / "branch_heavy.tra"
    if not br_path.exists():
        rng = random.Random(303)
        insns = []
        regs = [f"R{i}" for i in range(2, 12)]
        for _ in range(350):
            roll = rng.random()
            if roll < 0.35:
                op = rng.choice(["beq", "bne", "bgtz", "bltz"])
                insns.append(TraceInstruction(op, None, rng.choice(regs), "R0" if op in ("beq", "bne") else "IMM"))
            elif roll < 0.80:
                op = rng.choice(["slt", "slti", "addiu", "addu", "sll", "xor"])
                d, s1 = rng.choice(regs), rng.choice(regs)
                s2 = "IMM" if op in ("slti", "addiu", "sll") else rng.choice(regs)
                insns.append(TraceInstruction(op, d, s1, s2))
            else:
                op = rng.choice(["lw", "sw"])
                if op == "lw":
                    insns.append(TraceInstruction(op, rng.choice(regs), "IMM", "R29"))
                else:
                    insns.append(TraceInstruction(op, None, rng.choice(regs), "R29"))
        write_trace_file(br_path, insns, "PSATSim sample trace: branch_heavy.tra (control-flow intensive)")
    created["branch_heavy.tra"] = br_path

    # Discover all .tra files present in traces_dir (including extracted official PSATSim traces)
    for p in sorted(traces_path.glob("*.tra")):
        created[p.name] = p

    return created
