# PSATSim (Python + Flutter / Flet)

An interactive graphical superscalar out-of-order speculative processor simulator for power and performance analysis, recreated in Python with **Flet** (Flutter / Material 3) for modern readability.

Inspired by **PSATSim** ([original WCAE paper](https://www.taha-lab.org/psatsim/psatsim_wcae.pdf)) by Clint W. Smullen, IV and Tarek M. Taha (Clemson University).

## Features
- **In-Order Front End**: Configurable superscalar width (1–16) with Fetch, Decode, and Dispatch stages and statistical I-Cache miss stalls.
- **Out-of-Order Execution Core**:
  - Reorder Buffer (ROB), collapsible Register Mappings (`GPR`, `FPR`, `HI_LO`, `FCC`), and Rename Table.
  - **Distributed**, **Hybrid**, and **Centralized** Reservation Station Buffer architectures with color-coded producer dependency tags.
  - **Simple**, **Standard**, and **Complex** Execution Unit configurations with multi-cycle pipelines and D-Cache miss stalls.
- **Speculative Execution**: Statistical branch prediction with strikethrough visualization of misspeculated instructions and full pipeline flush + register-map recovery.
- **Dynamic Power Model**: CACTI/Wattch-inspired 350 nm dynamic power model ($P_d = C V_{dd}^2 a f$ at 600 MHz) with live power readouts and per-component breakdown.
- **Built-in & Custom Traces**: Ships with 12 compact `.tra.gz` traces (including `ijpeg.tra.gz` and `compress.tra.gz`) plus **Browse / Upload** support for any `.tra` or `.tra.gz` trace file.

## Run Locally (macOS / Windows / Linux)
```bash
python -m venv .venv
# Activate venv (macOS/Linux: source .venv/bin/activate | Windows: .venv\Scripts\activate)
pip install -r requirements-local.txt

# Native Flutter desktop app
python main.py

# Or in your web browser
python main.py --web
```

## License
Released under the [MIT License](LICENSE).
