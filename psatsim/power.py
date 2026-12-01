"""CACTI / Wattch-inspired 350 nm dynamic power model for PSATSim.

Follows Section 2.3 of Smullen & Taha ("PSATSim: An Interactive Graphical
Superscalar Architecture Simulator for Power and Performance Analysis"):
    P_d = C * V_dd^2 * a * f
- 350 nm process: V_dd = 2.5 V, f = 600 MHz (cycle time = 1.66667 ns).
- Caches (16 kB DM L1I, 16 kB DM L1D, optional 256 kB 4-way L2): activity factor = 100%.
- Regular structures (ROB, Rename, Register File, RS CAM, Front End): activity factor
  scaled linearly from 10% (aggressive conditional clocking floor) to 100%.
- Functional units: per-opcode dynamic energy + 10% clocking floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .config import SimConfig


VDD = 2.5  # Volts (350 nm process)
FREQ_HZ = 600_000_000.0  # 600 MHz -> Cycle time = 1.66667 ns (Figure 1)
CYCLE_TIME_NS = 1e9 / FREQ_HZ  # 1.6666667 ns
MIN_ACTIVITY = 0.10  # 10% Wattch conditional clocking floor


def _scaled_activity(utilization: float) -> float:
    """Linearly map utilization in [0, 1] to activity factor in [0.10, 1.00]."""
    u = max(0.0, min(1.0, utilization))
    return MIN_ACTIVITY + (1.0 - MIN_ACTIVITY) * u


def _array_energy_nj(entries: int, word_bits: int, read_ports: int, write_ports: int) -> float:
    """Approximate CACTI-style per-access energy (nJ) for an array structure at 350 nm."""
    ports = max(1, read_ports + write_ports)
    # Decoder + wordline + bitline scaling (sublinear in entries, superlinear in ports)
    decoder = 0.015 * math.log2(max(2, entries)) * ports
    wordline = 0.0022 * word_bits * (1.0 + 0.18 * (ports - 1)) * ports
    bitline = 0.00045 * entries * word_bits * (1.0 + 0.12 * (ports - 1))
    # Scale by V_dd^2 / 2.5^2 (nominal 1.0 at 2.5V)
    return (decoder + wordline + bitline) * ((VDD / 2.5) ** 2)


def _cam_energy_nj(entries: int, tag_bits: int, ports: int) -> float:
    """Approximate CACTI/Wattch CAM energy (nJ) for reservation stations (taglines + matchlines)."""
    p = max(1, ports)
    tagline = 0.0038 * entries * tag_bits * p
    matchline = 0.0045 * entries * p
    selection = 0.012 * entries * math.log2(max(2, entries))
    return (tagline + matchline + selection) * ((VDD / 2.5) ** 2)


@dataclass
class PowerAccumulator:
    """Tracks cycle-by-cycle energy (nJ) per architectural component."""

    config: SimConfig
    cycles: int = 0
    energy_nj: dict[str, float] = field(default_factory=lambda: {
        "Caches (L1/L2)": 0.0,
        "Front End & Dep Check": 0.0,
        "Reorder Buffer": 0.0,
        "Rename & Reg File": 0.0,
        "Reservation Stations": 0.0,
        "Functional Units": 0.0,
        "Clock Network": 0.0,
    })
    last_cycle_watts: float = 0.0

    # Precomputed peak per-cycle energies (nJ) for the current configuration
    _e_caches: float = field(init=False, default=0.0)
    _e_frontend: float = field(init=False, default=0.0)
    _e_rob: float = field(init=False, default=0.0)
    _e_rename_rf: float = field(init=False, default=0.0)
    _e_rs: float = field(init=False, default=0.0)
    _e_fu_base: float = field(init=False, default=0.0)
    _e_clock: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self._compute_structure_energies()

    def _compute_structure_energies(self) -> None:
        w = self.config.superscalar_factor
        num_eus = self.config.total_execution_units()

        # 1. Caches (350 nm: 16 kB DM L1I, 16 kB DM L1D, optional 256 kB 4-way L2)
        if self.config.memory_architecture == "System Only":
            self._e_caches = 0.35
        elif self.config.memory_architecture == "L1 and System":
            self._e_caches = 2.65 + 2.45  # L1I + L1D (100% activity)
        else:
            self._e_caches = 2.65 + 2.45 + 1.85  # L1I + L1D + L2

        # 2. Front End (Fetch/Decode/Dispatch + Dependency Check logic)
        dep_check = 0.14 * (w * (w - 1) / 2.0 + w)
        self._e_frontend = 0.45 * w + dep_check

        # 3. Reorder Buffer (array structure)
        self._e_rob = _array_energy_nj(
            entries=self.config.reorder_entries,
            word_bits=64,
            read_ports=w,
            write_ports=w,
        )

        # 4. Rename Table + Architectural Register File (64 regs: 32 GPR + 32 FPR)
        e_rename = _array_energy_nj(
            entries=self.config.rename_entries,
            word_bits=32,
            read_ports=2 * w,
            write_ports=w,
        )
        e_regfile = _array_energy_nj(
            entries=64,
            word_bits=64,
            read_ports=2 * w,
            write_ports=w,
        )
        self._e_rename_rf = e_rename + e_regfile

        # 5. Reservation Stations (CAM + Selection Logic)
        if self.config.rs_architecture == "Distributed":
            total_rs = num_eus * self.config.rs_per_buffer
        elif self.config.rs_architecture == "Hybrid":
            num_groups = len(self.config.get_unit_specs())
            total_rs = num_groups * self.config.rs_per_buffer
        else:  # Centralized
            total_rs = max(self.config.rs_per_buffer, self.config.rs_per_buffer * 4)
        self._e_rs = _cam_energy_nj(entries=total_rs, tag_bits=16, ports=w)

        # 6. Functional Units baseline (10% clocking floor across all units)
        self._e_fu_base = 0.08 * num_eus

        # 7. Clock Distribution Network (scales with width, structures, and EUs)
        self._e_clock = 1.80 + 0.35 * w + 0.18 * num_eus + 0.015 * (
            self.config.reorder_entries + self.config.rename_entries
        )

    def record_cycle(
        self,
        frontend_util: float,
        rob_util: float,
        rename_util: float,
        rs_util: float,
        fu_dynamic_nj: float,
    ) -> float:
        """Accumulate one cycle of dynamic energy and return instantaneous power (Watts)."""
        self.cycles += 1

        c_cache = self._e_caches  # 100% activity per Section 2.3
        c_front = self._e_frontend * _scaled_activity(frontend_util)
        c_rob = self._e_rob * _scaled_activity(rob_util)
        c_ren = self._e_rename_rf * _scaled_activity(rename_util)
        c_rs = self._e_rs * _scaled_activity(rs_util)
        c_fu = self._e_fu_base + fu_dynamic_nj
        c_clk = self._e_clock

        self.energy_nj["Caches (L1/L2)"] += c_cache
        self.energy_nj["Front End & Dep Check"] += c_front
        self.energy_nj["Reorder Buffer"] += c_rob
        self.energy_nj["Rename & Reg File"] += c_ren
        self.energy_nj["Reservation Stations"] += c_rs
        self.energy_nj["Functional Units"] += c_fu
        self.energy_nj["Clock Network"] += c_clk

        cycle_nj = c_cache + c_front + c_rob + c_ren + c_rs + c_fu + c_clk
        # Power (W) = Energy (J) / Time (s) = (nJ * 1e-9) / (CYCLE_TIME_NS * 1e-9) = nJ / CYCLE_TIME_NS
        self.last_cycle_watts = cycle_nj / CYCLE_TIME_NS
        return self.last_cycle_watts

    @property
    def average_power_watts(self) -> float:
        if self.cycles == 0:
            return 0.0
        total_nj = sum(self.energy_nj.values())
        return (total_nj / self.cycles) / CYCLE_TIME_NS

    def component_power_watts(self) -> dict[str, float]:
        if self.cycles == 0:
            return {k: 0.0 for k in self.energy_nj}
        return {k: (v / self.cycles) / CYCLE_TIME_NS for k, v in self.energy_nj.items()}
