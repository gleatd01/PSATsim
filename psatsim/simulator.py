"""Cycle-accurate speculative out-of-order superscalar simulator for PSATSim."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from .config import SimConfig
from .isa import (
    OpcodeSpec,
    TraceInstruction,
    eu_pipeline_stages,
    get_opcode_spec,
    is_real_register,
    parse_trace_file,
    unit_type_for_op,
)
from .power import CYCLE_TIME_NS, PowerAccumulator


# 24 high-contrast, Material-inspired instruction tag colors: (bg_hex, fg_hex)
INSTRUCTION_PALETTE: list[tuple[str, str]] = [
    ("#E53935", "#FFFFFF"),  # Red 600
    ("#43A047", "#FFFFFF"),  # Green 600
    ("#1E88E5", "#FFFFFF"),  # Blue 600
    ("#FB8C00", "#FFFFFF"),  # Orange 600
    ("#8E24AA", "#FFFFFF"),  # Purple 600
    ("#00ACC1", "#FFFFFF"),  # Cyan 600
    ("#D81B60", "#FFFFFF"),  # Pink 600
    ("#3949AB", "#FFFFFF"),  # Indigo 600
    ("#00897B", "#FFFFFF"),  # Teal 600
    ("#C0CA33", "#1A1C1E"),  # Lime 600
    ("#6D4C41", "#FFFFFF"),  # Brown 600
    ("#F4511E", "#FFFFFF"),  # Deep Orange 600
    ("#5E35B1", "#FFFFFF"),  # Deep Purple 600
    ("#039BE5", "#FFFFFF"),  # Light Blue 600
    ("#7CB342", "#1A1C1E"),  # Light Green 600
    ("#FFB300", "#1A1C1E"),  # Amber 600
    ("#EC407A", "#FFFFFF"),  # Pink 400
    ("#26A69A", "#FFFFFF"),  # Teal 400
    ("#5C6BC0", "#FFFFFF"),  # Indigo 400
    ("#EF5350", "#FFFFFF"),  # Red 400
    ("#29B6F6", "#1A1C1E"),  # Light Blue 400
    ("#AB47BC", "#FFFFFF"),  # Purple 400
    ("#FFA726", "#1A1C1E"),  # Orange 400
    ("#66BB6A", "#1A1C1E"),  # Green 400
]


def color_for_serial(serial: int) -> tuple[str, str]:
    """Return (bg_hex, fg_hex) for an instruction serial number."""
    return INSTRUCTION_PALETTE[serial % len(INSTRUCTION_PALETTE)]


@dataclass
class Instruction:
    """A dynamic in-flight instruction moving through the superscalar pipeline."""

    serial: int
    trace: TraceInstruction
    spec: OpcodeSpec
    bg_color: str
    fg_color: str
    misspeculated: bool = False
    is_mispredicted_branch: bool = False

    # Core tracking state
    rename_slot: int | None = None
    rs_buffer_id: int | None = None
    rs_slot: int | None = None
    src1_producer: "Instruction | None" = None
    src2_producer: "Instruction | None" = None

    executing: bool = False
    completed: bool = False
    committed: bool = False
    flushed: bool = False
    remaining_cycles: int = 0
    reg_map_snapshot: dict[str, "Instruction"] | None = None

    @property
    def opcode(self) -> str:
        return self.trace.opcode

    @property
    def dest(self) -> str | None:
        return self.trace.dest

    @property
    def src1(self) -> str | None:
        return self.trace.src1

    @property
    def src2(self) -> str | None:
        return self.trace.src2

    def src1_ready(self) -> bool:
        return self.src1_producer is None or self.src1_producer.completed or self.src1_producer.committed

    def src2_ready(self) -> bool:
        return self.src2_producer is None or self.src2_producer.completed or self.src2_producer.committed

    def is_ready_to_issue(self) -> bool:
        return (not self.executing) and (not self.completed) and self.src1_ready() and self.src2_ready()

    def tooltip_text(self) -> str:
        ops = " ".join(x for x in (self.dest, self.src1, self.src2) if x)
        status = "Completed (ready to commit)" if self.completed else (
            f"Executing ({self.remaining_cycles} cyc left)" if self.executing else "Waiting in core"
        )
        if self.misspeculated:
            status = f"MISSPECULATED | {status}"
        deps = []
        if self.src1_producer is not None:
            deps.append(f"src1<-#{self.src1_producer.serial}({'ready' if self.src1_ready() else 'wait'})")
        if self.src2_producer is not None:
            deps.append(f"src2<-#{self.src2_producer.serial}({'ready' if self.src2_ready() else 'wait'})")
        dep_str = f"\nDeps: {', '.join(deps)}" if deps else ""
        return f"#{self.serial}  {self.opcode} {ops}\n{status}{dep_str}"


@dataclass
class ReservationBuffer:
    """A reservation station buffer (distributed, hybrid, or centralized)."""

    buffer_id: int
    label: str
    accepted_unit_types: set[str]
    capacity: int
    slots: list[Instruction | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.slots:
            self.slots = [None] * self.capacity

    def free_slot_index(self) -> int | None:
        for i, item in enumerate(self.slots):
            if item is None:
                return i
        return None

    def free_count(self) -> int:
        return sum(1 for item in self.slots if item is None)

    def occupied_count(self) -> int:
        return sum(1 for item in self.slots if item is not None)


@dataclass
class ExecutionUnit:
    """A pipelined or multi-cycle execution unit."""

    unit_id: int
    unit_type: str
    label: str
    rs_buffer_id: int
    stages: list[Instruction | None] = field(default_factory=list)
    stalled_on_dcache: bool = False

    def __post_init__(self) -> None:
        if not self.stages:
            self.stages = [None] * eu_pipeline_stages(self.unit_type)


class PSATSimulator:
    """Cycle-accurate PSATSim superscalar processor simulator."""

    def __init__(self, config: SimConfig, base_dir: str | Path = ".") -> None:
        self.base_dir = Path(base_dir)
        self.config = config.clamp()
        self.trace: list[TraceInstruction] = []
        self._load_trace()
        self.reset()

    def _resolve_trace_path(self) -> Path:
        p = Path(self.config.trace_file)
        if p.is_absolute():
            return p
        return self.base_dir / p

    def _load_trace(self) -> None:
        trace_path = self._resolve_trace_path()
        if trace_path.exists():
            self.trace = parse_trace_file(trace_path)
        else:
            self.trace = []

    def reset(
        self,
        new_config: SimConfig | None = None,
        custom_trace: list[TraceInstruction] | None = None,
    ) -> None:
        """Reset simulation state (optionally applying a new configuration or in-memory trace)."""
        if new_config is not None:
            self.config = new_config.clamp()
            if custom_trace is not None:
                self.trace = list(custom_trace)
            else:
                self._load_trace()
        elif custom_trace is not None:
            self.trace = list(custom_trace)

        self.rng = random.Random(self.config.seed)
        self.power = PowerAccumulator(self.config)

        # Counters & stats
        self.cycle: int = 0
        self.committed_count: int = 0
        self.icache_misses: int = 0
        self.dcache_misses: int = 0
        self.branches_encountered: int = 0
        self.misspeculated_branches: int = 0
        self.fetch_latency: int = 0

        # Trace pointers
        self.pc: int = 0
        self.spec_pc: int = 0
        self.next_serial: int = 1
        self.misspeculating_branch: Instruction | None = None
        self.spec_stall_branch: Instruction | None = None

        # Front-end pipeline stages
        self.fetch_stage: list[Instruction] = []
        self.decode_stage: list[Instruction] = []
        self.dispatch_stage: list[Instruction] = []

        # Out-of-order core structures
        self.rob: list[Instruction] = []
        self.rename_table: list[Instruction | None] = [None] * self.config.rename_entries
        self.reg_map: dict[str, Instruction] = {}

        # Build Execution Units & Reservation Station Buffers per config
        self.exec_units: list[ExecutionUnit] = []
        self.rs_buffers: list[ReservationBuffer] = []
        self._build_execution_core()

        # Back end (committed in most recent cycle)
        self.last_committed: list[Instruction] = []
        self.finished: bool = len(self.trace) == 0

    def _build_execution_core(self) -> None:
        specs = self.config.get_unit_specs()
        rs_arch = self.config.rs_architecture
        rs_cap = self.config.rs_per_buffer

        if rs_arch == "Centralized":
            all_types = {ut for ut, _, _ in specs}
            total_cap = max(rs_cap, rs_cap * max(2, len(specs)))
            self.rs_buffers.append(
                ReservationBuffer(
                    buffer_id=0,
                    label="Centralized RSB",
                    accepted_unit_types=all_types,
                    capacity=total_cap,
                )
            )
            uid = 0
            for ut, label, count in specs:
                for _ in range(count):
                    self.exec_units.append(
                        ExecutionUnit(unit_id=uid, unit_type=ut, label=label, rs_buffer_id=0)
                    )
                    uid += 1

        elif rs_arch == "Hybrid":
            uid = 0
            for bid, (ut, label, count) in enumerate(specs):
                self.rs_buffers.append(
                    ReservationBuffer(
                        buffer_id=bid,
                        label=f"{label} RSB",
                        accepted_unit_types={ut},
                        capacity=rs_cap,
                    )
                )
                for _ in range(count):
                    self.exec_units.append(
                        ExecutionUnit(unit_id=uid, unit_type=ut, label=label, rs_buffer_id=bid)
                    )
                    uid += 1

        else:  # Distributed: 1 RSB per execution unit
            uid = 0
            for ut, label, count in specs:
                for _ in range(count):
                    self.rs_buffers.append(
                        ReservationBuffer(
                            buffer_id=uid,
                            label=f"{label}",
                            accepted_unit_types={ut},
                            capacity=rs_cap,
                        )
                    )
                    self.exec_units.append(
                        ExecutionUnit(unit_id=uid, unit_type=ut, label=label, rs_buffer_id=uid)
                    )
                    uid += 1

    @property
    def ipc(self) -> float:
        return (self.committed_count / self.cycle) if self.cycle > 0 else 0.0

    @property
    def execution_time_ns(self) -> float:
        return self.cycle * CYCLE_TIME_NS

    @property
    def progress(self) -> float:
        if not self.trace:
            return 1.0
        return min(1.0, self.committed_count / len(self.trace))

    def _sample_icache_stall(self) -> int:
        """Return additional stall cycles for an instruction fetch."""
        arch = self.config.memory_architecture
        if arch == "System Only":
            self.icache_misses += 1
            return max(0, self.config.system_mem_latency - 1)

        # L1 Code Cache check
        if self.rng.random() * 100.0 <= self.config.l1_code_hitrate:
            return max(0, self.config.l1_code_latency - 1)

        # L1 Code miss
        self.icache_misses += 1
        if arch == "L1, L2, and System":
            if self.rng.random() * 100.0 <= self.config.l2_hitrate:
                return max(0, self.config.l1_code_latency + self.config.l2_latency - 1)
            return max(0, self.config.l1_code_latency + self.config.l2_latency + self.config.system_mem_latency - 1)

        return max(0, self.config.l1_code_latency + self.config.system_mem_latency - 1)

    def _sample_dcache_latency(self) -> tuple[int, bool]:
        """Return (cycles_in_final_mem_stage, was_miss) for a data memory access."""
        arch = self.config.memory_architecture
        if arch == "System Only":
            self.dcache_misses += 1
            return (max(1, self.config.system_mem_latency), True)

        if self.rng.random() * 100.0 <= self.config.l1_data_hitrate:
            return (max(1, self.config.l1_data_latency), False)

        # L1 Data miss
        self.dcache_misses += 1
        if arch == "L1, L2, and System":
            if self.rng.random() * 100.0 <= self.config.l2_hitrate:
                return (max(1, self.config.l1_data_latency + self.config.l2_latency), True)
            return (
                max(1, self.config.l1_data_latency + self.config.l2_latency + self.config.system_mem_latency),
                True,
            )

        return (max(1, self.config.l1_data_latency + self.config.system_mem_latency), True)

    def _flush_misspeculated(self, branch: Instruction) -> None:
        """Flush all misspeculated instructions younger than `branch`."""
        branch_serial = branch.serial

        def _is_wrong_path(ins: Instruction | None) -> bool:
            return ins is not None and (ins.misspeculated or ins.serial > branch_serial)

        # Clear front end
        self.fetch_stage = [i for i in self.fetch_stage if not _is_wrong_path(i)]
        self.decode_stage = [i for i in self.decode_stage if not _is_wrong_path(i)]
        self.dispatch_stage = [i for i in self.dispatch_stage if not _is_wrong_path(i)]

        # Clear ROB
        kept_rob: list[Instruction] = []
        for ins in self.rob:
            if _is_wrong_path(ins):
                ins.flushed = True
            else:
                kept_rob.append(ins)
        self.rob = kept_rob

        # Clear Rename Table
        for idx, ins in enumerate(self.rename_table):
            if _is_wrong_path(ins):
                self.rename_table[idx] = None

        # Clear Reservation Stations
        for rsb in self.rs_buffers:
            for idx, ins in enumerate(rsb.slots):
                if _is_wrong_path(ins):
                    rsb.slots[idx] = None

        # Clear Execution Units
        for eu in self.exec_units:
            for idx, ins in enumerate(eu.stages):
                if _is_wrong_path(ins):
                    eu.stages[idx] = None
            if eu.stages[-1] is None:
                eu.stalled_on_dcache = False

        # Restore Register Mappings snapshot from when the branch was dispatched
        if branch.reg_map_snapshot is not None:
            restored: dict[str, Instruction] = {}
            for reg, prod in branch.reg_map_snapshot.items():
                if not prod.committed and not prod.flushed:
                    restored[reg] = prod
            self.reg_map = restored
        else:
            self.reg_map = {r: p for r, p in self.reg_map.items() if not _is_wrong_path(p) and not p.committed}

        if self.misspeculating_branch is branch:
            self.misspeculating_branch = None
        if self.spec_stall_branch is branch:
            self.spec_stall_branch = None

    def _find_rs_for_unit_type(self, u_type: str) -> ReservationBuffer | None:
        """Pick an available reservation station buffer that serves `u_type`."""
        candidates = [rsb for rsb in self.rs_buffers if u_type in rsb.accepted_unit_types and rsb.free_count() > 0]
        if not candidates:
            return None
        # Prefer the buffer with the most free slots to balance load across distributed EUs
        return max(candidates, key=lambda r: r.free_count())

    def step(self) -> bool:
        """Advance the processor by exactly one clock cycle. Returns False when finished."""
        if self.finished:
            return False

        self.cycle += 1
        w = self.config.superscalar_factor
        fu_dynamic_nj = 0.0

        # ------------------------------------------------------------------
        # 1. COMMIT (In-order Back End)
        # ------------------------------------------------------------------
        self.last_committed = []
        while self.rob and len(self.last_committed) < w:
            head = self.rob[0]
            if head.misspeculated or not head.completed:
                break
            self.rob.pop(0)
            head.committed = True
            self.committed_count += 1
            self.last_committed.append(head)
            if head.rename_slot is not None and self.rename_table[head.rename_slot] is head:
                self.rename_table[head.rename_slot] = None
            if head.dest and self.reg_map.get(head.dest) is head:
                del self.reg_map[head.dest]

        # ------------------------------------------------------------------
        # 2. EXECUTE (Advance & Complete Execution Units)
        # ------------------------------------------------------------------
        resolved_mispredicts: list[Instruction] = []
        for eu in self.exec_units:
            last_idx = len(eu.stages) - 1
            tail = eu.stages[last_idx]
            if tail is not None:
                tail.remaining_cycles -= 1
                if tail.remaining_cycles <= 0:
                    eu.stages[last_idx] = None
                    eu.stalled_on_dcache = False
                    tail.executing = False
                    tail.completed = True
                    # Free its reservation station slot upon completion (Section 2.1)
                    if tail.rs_buffer_id is not None and tail.rs_slot is not None:
                        rsb = self.rs_buffers[tail.rs_buffer_id]
                        if rsb.slots[tail.rs_slot] is tail:
                            rsb.slots[tail.rs_slot] = None
                        tail.rs_slot = None
                    if tail.is_mispredicted_branch:
                        resolved_mispredicts.append(tail)

            # Advance earlier pipeline stages unless memory unit is stalled on D-Cache miss
            if not eu.stalled_on_dcache:
                for i in range(last_idx - 1, -1, -1):
                    ins = eu.stages[i]
                    if ins is not None and eu.stages[i + 1] is None:
                        eu.stages[i + 1] = ins
                        eu.stages[i] = None
                        if i + 1 == last_idx:
                            if ins.spec.is_memory:
                                lat, was_miss = self._sample_dcache_latency()
                                ins.remaining_cycles = lat
                                eu.stalled_on_dcache = was_miss and lat > 1
                            else:
                                ins.remaining_cycles = max(1, ins.spec.exec_latency - last_idx)

        for br in resolved_mispredicts:
            self._flush_misspeculated(br)

        # ------------------------------------------------------------------
        # 3. ISSUE (Reservation Stations -> Execution Units)
        # ------------------------------------------------------------------
        for eu in self.exec_units:
            if eu.stages[0] is not None or eu.stalled_on_dcache:
                continue
            rsb = self.rs_buffers[eu.rs_buffer_id]
            # Pick oldest ready instruction compatible with this EU
            ready_candidates = [
                ins
                for ins in rsb.slots
                if ins is not None
                and ins.is_ready_to_issue()
                and unit_type_for_op(ins.spec.op_class, self.config.eu_architecture) == eu.unit_type
            ]
            if not ready_candidates:
                continue
            chosen = min(ready_candidates, key=lambda x: x.serial)
            chosen.executing = True
            eu.stages[0] = chosen
            fu_dynamic_nj += chosen.spec.base_energy_nj

            if len(eu.stages) == 1:
                if chosen.spec.is_memory:
                    lat, was_miss = self._sample_dcache_latency()
                    chosen.remaining_cycles = lat
                    eu.stalled_on_dcache = was_miss and lat > 1
                else:
                    chosen.remaining_cycles = max(1, chosen.spec.exec_latency)

        # ------------------------------------------------------------------
        # 4. DISPATCH (Dispatch -> ROB + Rename Table + Register Map + RS)
        # ------------------------------------------------------------------
        dispatched_this_cycle = 0
        while self.dispatch_stage:
            ins = self.dispatch_stage[0]
            if len(self.rob) >= self.config.reorder_entries:
                break
            # Find free rename slot
            free_rename = next((i for i, slot in enumerate(self.rename_table) if slot is None), None)
            if free_rename is None:
                break
            u_type = unit_type_for_op(ins.spec.op_class, self.config.eu_architecture)
            rsb = self._find_rs_for_unit_type(u_type)
            if rsb is None:
                break
            rs_slot = rsb.free_slot_index()
            if rs_slot is None:
                break

            # Pop from dispatch and allocate core resources
            self.dispatch_stage.pop(0)
            dispatched_this_cycle += 1

            # Resolve source register dependencies via Register Map
            if is_real_register(ins.src1):
                ins.src1_producer = self.reg_map.get(ins.src1)  # type: ignore[arg-type]
            if is_real_register(ins.src2):
                ins.src2_producer = self.reg_map.get(ins.src2)  # type: ignore[arg-type]

            # Update Register Map for destination
            if is_real_register(ins.dest):
                self.reg_map[ins.dest] = ins  # type: ignore[index]

            # Save snapshot if this is a mispredicted branch
            if ins.is_mispredicted_branch:
                ins.reg_map_snapshot = dict(self.reg_map)

            # Insert into ROB, Rename Table, and Reservation Station
            self.rob.append(ins)
            self.rename_table[free_rename] = ins
            ins.rename_slot = free_rename
            rsb.slots[rs_slot] = ins
            ins.rs_buffer_id = rsb.buffer_id
            ins.rs_slot = rs_slot

        # ------------------------------------------------------------------
        # 5. DECODE -> DISPATCH
        # ------------------------------------------------------------------
        while self.decode_stage and len(self.dispatch_stage) < w:
            self.dispatch_stage.append(self.decode_stage.pop(0))

        # ------------------------------------------------------------------
        # 6. FETCH -> DECODE
        # ------------------------------------------------------------------
        while self.fetch_stage and len(self.decode_stage) < w:
            self.decode_stage.append(self.fetch_stage.pop(0))

        # ------------------------------------------------------------------
        # 7. FETCH (Trace -> Fetch Stage)
        # ------------------------------------------------------------------
        if self.fetch_latency > 0:
            self.fetch_latency -= 1
        elif self.spec_stall_branch is None and len(self.fetch_stage) == 0:
            fetched_any = False
            for _ in range(w):
                if self.misspeculating_branch is not None:
                    if not self.trace:
                        break
                    t_ins = self.trace[self.spec_pc % len(self.trace)]
                    self.spec_pc = (self.spec_pc + 1) % len(self.trace)
                    is_misspec = True
                else:
                    if self.pc >= len(self.trace):
                        break
                    t_ins = self.trace[self.pc]
                    self.pc += 1
                    is_misspec = False

                serial = self.next_serial
                self.next_serial += 1
                bg, fg = color_for_serial(serial)
                spec = get_opcode_spec(t_ins.opcode)
                ins = Instruction(
                    serial=serial,
                    trace=t_ins,
                    spec=spec,
                    bg_color=bg,
                    fg_color=fg,
                    misspeculated=is_misspec,
                )

                if spec.is_branch and not is_misspec:
                    self.branches_encountered += 1
                    if self.rng.random() * 100.0 > self.config.speculative_accuracy:
                        self.misspeculated_branches += 1
                        ins.is_mispredicted_branch = True
                        if self.config.branch_misspeculation:
                            self.misspeculating_branch = ins
                            self.spec_pc = (self.pc + 17) % max(1, len(self.trace))
                        else:
                            self.spec_stall_branch = ins
                            self.fetch_stage.append(ins)
                            fetched_any = True
                            break

                self.fetch_stage.append(ins)
                fetched_any = True

            if fetched_any:
                self.fetch_latency = self._sample_icache_stall()

        # ------------------------------------------------------------------
        # 8. POWER ACCOUNTING (Wattch 350 nm model)
        # ------------------------------------------------------------------
        frontend_active = len(self.fetch_stage) + len(self.decode_stage) + len(self.dispatch_stage)
        frontend_util = frontend_active / max(1, 3 * w)
        rob_util = len(self.rob) / max(1, self.config.reorder_entries)
        rename_used = sum(1 for x in self.rename_table if x is not None)
        rename_util = rename_used / max(1, self.config.rename_entries)
        total_rs_slots = sum(r.capacity for r in self.rs_buffers)
        used_rs_slots = sum(r.occupied_count() for r in self.rs_buffers)
        rs_util = used_rs_slots / max(1, total_rs_slots)

        self.power.record_cycle(
            frontend_util=frontend_util,
            rob_util=rob_util,
            rename_util=rename_util,
            rs_util=rs_util,
            fu_dynamic_nj=fu_dynamic_nj,
        )

        # Check termination condition
        if (
            self.pc >= len(self.trace)
            and self.misspeculating_branch is None
            and not self.fetch_stage
            and not self.decode_stage
            and not self.dispatch_stage
            and not self.rob
        ):
            self.finished = True
            return False

        return True

    def step_n(self, n: int) -> int:
        """Advance up to `n` cycles. Returns number of cycles executed."""
        ran = 0
        for _ in range(n):
            if self.finished:
                break
            self.step()
            ran += 1
        return ran

    def run_to_end(self, max_cycles: int = 2_000_000) -> int:
        """Run until the trace completes (or safety cap)."""
        ran = 0
        while not self.finished and ran < max_cycles:
            self.step()
            ran += 1
        return ran

    def to_output_xml_string(self) -> str:
        """Serialize XML configuration, seed, and execution results to a UTF-8 string."""
        root = ET.Element("psatsim_output")
        root.append(self.config.to_xml_element())

        res = ET.SubElement(root, "results")
        ET.SubElement(res, "instructions").text = str(self.committed_count)
        ET.SubElement(res, "cycles").text = str(self.cycle)
        ET.SubElement(res, "power_watts").text = f"{self.power.average_power_watts:.4f}"
        ET.SubElement(res, "ipc").text = f"{self.ipc:.5f}"
        ET.SubElement(res, "execution_time_ns").text = f"{self.execution_time_ns:.2f}"
        ET.SubElement(res, "cycle_time_ns").text = f"{CYCLE_TIME_NS:.5f}"
        ET.SubElement(res, "icache_misses").text = str(self.icache_misses)
        ET.SubElement(res, "dcache_misses").text = str(self.dcache_misses)
        ET.SubElement(res, "branches").text = str(self.branches_encountered)
        ET.SubElement(res, "misspeculated_branches").text = str(self.misspeculated_branches)

        pb = ET.SubElement(res, "power_breakdown_watts")
        for comp, watts in self.power.component_power_watts().items():
            el = ET.SubElement(pb, "component", name=comp)
            el.text = f"{watts:.4f}"

        ET.indent(root, space="  ")
        return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")

    def write_output_file(self, path: str | Path | None = None) -> Path:
        """Save XML configuration, seed, and execution results (per Section 3)."""
        out_path = Path(path) if path is not None else (self.base_dir / self.config.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_output_xml_string(), encoding="utf-8")
        return out_path
