"""Configuration model and XML persistence for PSATSim."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET


EU_ARCHITECTURES = ("Simple", "Standard", "Complex")
RS_ARCHITECTURES = ("Distributed", "Hybrid", "Centralized")
MEMORY_ARCHITECTURES = ("System Only", "L1 and System", "L1, L2, and System")


@dataclass
class SimConfig:
    """Processor configuration matching PSATSim's 3-tab options dialog."""

    # General tab (Figure 4)
    superscalar_factor: int = 4
    rename_entries: int = 16
    reorder_entries: int = 20
    trace_file: str = "traces/compress.tra.gz"
    output_file: str = "satsim.out"
    seed: int = 42

    # Execution tab (Figure 5 & Table 2)
    eu_architecture: str = "Standard"
    rs_architecture: str = "Distributed"
    rs_per_buffer: int = 2

    # Simple EU counts
    alu_units: int = 2

    # Standard EU counts
    integer_units: int = 2
    fp_units: int = 2

    # Complex EU counts
    iadd_units: int = 2
    imult_units: int = 1
    idiv_units: int = 1
    fpadd_units: int = 1
    fpmult_units: int = 1
    fpdiv_units: int = 1
    fpsqrt_units: int = 1
    load_units: int = 1
    store_units: int = 1

    # Shared across Simple / Standard / Complex
    branch_units: int = 2
    memory_units: int = 1

    # Memory / Branching tab (Figure 7)
    memory_architecture: str = "L1 and System"
    branch_misspeculation: bool = True
    speculative_accuracy: float = 98.0
    system_mem_latency: int = 20
    l1_code_latency: int = 1
    l1_code_hitrate: float = 99.0
    l1_data_latency: int = 1
    l1_data_hitrate: float = 97.0
    l2_latency: int = 6
    l2_hitrate: float = 95.0

    def clamp(self) -> "SimConfig":
        """Clamp numeric fields to valid PSATSim ranges."""
        self.superscalar_factor = max(1, min(16, int(self.superscalar_factor)))
        self.rename_entries = max(1, min(512, int(self.rename_entries)))
        self.reorder_entries = max(1, min(512, int(self.reorder_entries)))
        self.rs_per_buffer = max(1, min(16, int(self.rs_per_buffer)))
        for attr in (
            "alu_units",
            "integer_units",
            "fp_units",
            "iadd_units",
            "imult_units",
            "idiv_units",
            "fpadd_units",
            "fpmult_units",
            "fpdiv_units",
            "fpsqrt_units",
            "load_units",
            "store_units",
            "branch_units",
            "memory_units",
        ):
            setattr(self, attr, max(1, min(8, int(getattr(self, attr)))))
        self.speculative_accuracy = max(0.0, min(100.0, float(self.speculative_accuracy)))
        self.system_mem_latency = max(1, min(500, int(self.system_mem_latency)))
        self.l1_code_latency = max(1, min(50, int(self.l1_code_latency)))
        self.l1_code_hitrate = max(0.0, min(100.0, float(self.l1_code_hitrate)))
        self.l1_data_latency = max(1, min(50, int(self.l1_data_latency)))
        self.l1_data_hitrate = max(0.0, min(100.0, float(self.l1_data_hitrate)))
        self.l2_latency = max(1, min(100, int(self.l2_latency)))
        self.l2_hitrate = max(0.0, min(100.0, float(self.l2_hitrate)))
        if self.eu_architecture not in EU_ARCHITECTURES:
            self.eu_architecture = "Standard"
        if self.rs_architecture not in RS_ARCHITECTURES:
            self.rs_architecture = "Distributed"
        if self.memory_architecture not in MEMORY_ARCHITECTURES:
            self.memory_architecture = "L1 and System"
        return self

    def get_unit_specs(self) -> list[tuple[str, str, int]]:
        """Return list of (unit_type, display_label, count) for active EU architecture."""
        if self.eu_architecture == "Simple":
            return [
                ("ALU", "ALU", self.alu_units),
                ("Branch", "Branch", self.branch_units),
                ("Memory", "Memory", self.memory_units),
            ]
        if self.eu_architecture == "Complex":
            return [
                ("IAdd", "IAdd", self.iadd_units),
                ("IMult", "IMult", self.imult_units),
                ("IDiv", "IDiv", self.idiv_units),
                ("FPAdd", "FPAdd", self.fpadd_units),
                ("FPMult", "FPMult", self.fpmult_units),
                ("FPDiv", "FPDiv", self.fpdiv_units),
                ("FPSqrt", "FPSqrt", self.fpsqrt_units),
                ("Branch", "Branch", self.branch_units),
                ("Load", "Load", self.load_units),
                ("Store", "Store", self.store_units),
            ]
        # Standard
        return [
            ("Integer", "Integer", self.integer_units),
            ("Floating", "Floating", self.fp_units),
            ("Branch", "Branch", self.branch_units),
            ("Memory", "Memory", self.memory_units),
        ]

    def total_execution_units(self) -> int:
        return sum(count for _, _, count in self.get_unit_specs())

    def to_xml_element(self) -> ET.Element:
        root = ET.Element("psatsim_config")

        gen = ET.SubElement(root, "general")
        ET.SubElement(gen, "superscalar_factor").text = str(self.superscalar_factor)
        ET.SubElement(gen, "rename_entries").text = str(self.rename_entries)
        ET.SubElement(gen, "reorder_entries").text = str(self.reorder_entries)
        ET.SubElement(gen, "trace_file").text = self.trace_file
        ET.SubElement(gen, "output_file").text = self.output_file
        ET.SubElement(gen, "seed").text = str(self.seed)

        exe = ET.SubElement(root, "execution")
        ET.SubElement(exe, "eu_architecture").text = self.eu_architecture
        ET.SubElement(exe, "rs_architecture").text = self.rs_architecture
        ET.SubElement(exe, "rs_per_buffer").text = str(self.rs_per_buffer)
        for attr in (
            "alu_units",
            "integer_units",
            "fp_units",
            "iadd_units",
            "imult_units",
            "idiv_units",
            "fpadd_units",
            "fpmult_units",
            "fpdiv_units",
            "fpsqrt_units",
            "load_units",
            "store_units",
            "branch_units",
            "memory_units",
        ):
            ET.SubElement(exe, attr).text = str(getattr(self, attr))

        mem = ET.SubElement(root, "memory_branch")
        ET.SubElement(mem, "memory_architecture").text = self.memory_architecture
        ET.SubElement(mem, "branch_misspeculation").text = str(self.branch_misspeculation).lower()
        ET.SubElement(mem, "speculative_accuracy").text = f"{self.speculative_accuracy:.2f}"
        ET.SubElement(mem, "system_mem_latency").text = str(self.system_mem_latency)
        ET.SubElement(mem, "l1_code_latency").text = str(self.l1_code_latency)
        ET.SubElement(mem, "l1_code_hitrate").text = f"{self.l1_code_hitrate:.2f}"
        ET.SubElement(mem, "l1_data_latency").text = str(self.l1_data_latency)
        ET.SubElement(mem, "l1_data_hitrate").text = f"{self.l1_data_hitrate:.2f}"
        ET.SubElement(mem, "l2_latency").text = str(self.l2_latency)
        ET.SubElement(mem, "l2_hitrate").text = f"{self.l2_hitrate:.2f}"

        return root

    def save_xml(self, path: str | Path) -> None:
        root = self.to_xml_element()
        ET.indent(root, space="  ")
        tree = ET.ElementTree(root)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tree.write(path, encoding="utf-8", xml_declaration=True)

    @classmethod
    def from_xml(cls, path: str | Path) -> "SimConfig":
        tree = ET.parse(path)
        root = tree.getroot()
        cfg = cls()

        def _get(section: str, tag: str, cast, default):
            sec = root.find(section)
            if sec is None:
                return default
            el = sec.find(tag)
            if el is None or el.text is None:
                return default
            try:
                if cast is bool:
                    return el.text.strip().lower() in ("true", "1", "yes")
                return cast(el.text.strip())
            except ValueError:
                return default

        cfg.superscalar_factor = _get("general", "superscalar_factor", int, cfg.superscalar_factor)
        cfg.rename_entries = _get("general", "rename_entries", int, cfg.rename_entries)
        cfg.reorder_entries = _get("general", "reorder_entries", int, cfg.reorder_entries)
        cfg.trace_file = _get("general", "trace_file", str, cfg.trace_file)
        cfg.output_file = _get("general", "output_file", str, cfg.output_file)
        cfg.seed = _get("general", "seed", int, cfg.seed)

        cfg.eu_architecture = _get("execution", "eu_architecture", str, cfg.eu_architecture)
        cfg.rs_architecture = _get("execution", "rs_architecture", str, cfg.rs_architecture)
        cfg.rs_per_buffer = _get("execution", "rs_per_buffer", int, cfg.rs_per_buffer)
        for attr in (
            "alu_units",
            "integer_units",
            "fp_units",
            "iadd_units",
            "imult_units",
            "idiv_units",
            "fpadd_units",
            "fpmult_units",
            "fpdiv_units",
            "fpsqrt_units",
            "load_units",
            "store_units",
            "branch_units",
            "memory_units",
        ):
            setattr(cfg, attr, _get("execution", attr, int, getattr(cfg, attr)))

        cfg.memory_architecture = _get("memory_branch", "memory_architecture", str, cfg.memory_architecture)
        cfg.branch_misspeculation = _get("memory_branch", "branch_misspeculation", bool, cfg.branch_misspeculation)
        cfg.speculative_accuracy = _get("memory_branch", "speculative_accuracy", float, cfg.speculative_accuracy)
        cfg.system_mem_latency = _get("memory_branch", "system_mem_latency", int, cfg.system_mem_latency)
        cfg.l1_code_latency = _get("memory_branch", "l1_code_latency", int, cfg.l1_code_latency)
        cfg.l1_code_hitrate = _get("memory_branch", "l1_code_hitrate", float, cfg.l1_code_hitrate)
        cfg.l1_data_latency = _get("memory_branch", "l1_data_latency", int, cfg.l1_data_latency)
        cfg.l1_data_hitrate = _get("memory_branch", "l1_data_hitrate", float, cfg.l1_data_hitrate)
        cfg.l2_latency = _get("memory_branch", "l2_latency", int, cfg.l2_latency)
        cfg.l2_hitrate = _get("memory_branch", "l2_hitrate", float, cfg.l2_hitrate)

        return cfg.clamp()
