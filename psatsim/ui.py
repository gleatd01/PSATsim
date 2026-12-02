"""Flutter / Material 3 graphical interface for PSATSim built with Flet."""

from __future__ import annotations

import asyncio
from pathlib import Path
import flet as ft

from .config import (
    EU_ARCHITECTURES,
    MEMORY_ARCHITECTURES,
    RS_ARCHITECTURES,
    SimConfig,
)
from .isa import TraceInstruction, generate_sample_traces, parse_trace_bytes
from .power import CYCLE_TIME_NS
from .simulator import ExecutionUnit, Instruction, PSATSimulator, ReservationBuffer


# ---------------------------------------------------------------------------
# Theme palette helper (clean Material 3 Light & Dark surfaces)
# ---------------------------------------------------------------------------
class Palette:
    def __init__(self, dark: bool = False) -> None:
        self.dark = dark
        if dark:
            self.bg = "#0B1120"
            self.surface = "#131C31"
            self.surface_alt = "#1B2640"
            self.border = "#2A3856"
            self.text = "#F1F5F9"
            self.text_muted = "#94A3B8"
            self.accent = "#818CF8"
            self.accent_soft = "#1E294B"
            self.empty_cell = "#0F172A"
            self.ready_bg = "#1E293B"
            self.ready_border = "#475569"
            self.misspec_tint = "#3B1520"
            self.misspec_border = "#F43F5E"
            self.success = "#34D399"
            self.warning = "#FBBF24"
            self.danger = "#FB7185"
        else:
            self.bg = "#F1F5F9"
            self.surface = "#FFFFFF"
            self.surface_alt = "#F8FAFC"
            self.border = "#CBD5E1"
            self.text = "#0F172A"
            self.text_muted = "#64748B"
            self.accent = "#4F46E5"
            self.accent_soft = "#EEF2FF"
            self.empty_cell = "#F8FAFC"
            self.ready_bg = "#F1F5F9"
            self.ready_border = "#94A3B8"
            self.misspec_tint = "#FFF1F2"
            self.misspec_border = "#E11D48"
            self.success = "#059669"
            self.warning = "#D97706"
            self.danger = "#E11D48"


# ---------------------------------------------------------------------------
# Reusable UI building blocks
# ---------------------------------------------------------------------------
def _text_style(strikethrough: bool = False) -> ft.TextStyle | None:
    if strikethrough:
        return ft.TextStyle(decoration=ft.TextDecoration.LINE_THROUGH)
    return None


def make_serial_badge(
    ins: Instruction,
    pal: Palette,
    uncolor_if_completed: bool = True,
    width: int = 46,
    height: int = 24,
) -> ft.Container:
    """Color-coded serial number chip (uncolored once completed, strikethrough if misspeculated)."""
    use_color = not (uncolor_if_completed and ins.completed)
    bg = ins.bg_color if use_color else pal.ready_bg
    fg = ins.fg_color if use_color else pal.text
    border_col = pal.misspec_border if ins.misspeculated else (
        ins.bg_color if use_color else pal.ready_border
    )
    return ft.Container(
        content=ft.Text(
            str(ins.serial),
            size=11,
            weight=ft.FontWeight.BOLD,
            color=fg,
            font_family="monospace",
            style=_text_style(ins.misspeculated),
            no_wrap=True,
        ),
        width=width,
        height=height,
        alignment=ft.Alignment.CENTER,
        bgcolor=bg,
        border=ft.Border.all(1.5 if ins.misspeculated else 1, border_col),
        border_radius=ft.BorderRadius.all(6),
        tooltip=ins.tooltip_text(),
    )


def make_section_card(
    title: str,
    content: ft.Control,
    pal: Palette,
    subtitle: str = "",
    trailing: ft.Control | None = None,
    padding: int = 10,
    expand: bool = False,
) -> ft.Container:
    header_items: list[ft.Control] = [
        ft.Text(title, size=13, weight=ft.FontWeight.W_700, color=pal.text),
    ]
    if subtitle:
        header_items.append(
            ft.Container(
                content=ft.Text(subtitle, size=11, color=pal.accent, weight=ft.FontWeight.W_600),
                bgcolor=pal.accent_soft,
                padding=ft.Padding.symmetric(horizontal=8, vertical=2),
                border_radius=ft.BorderRadius.all(10),
            )
        )
    header_row = ft.Row(
        controls=[
            ft.Row(controls=header_items, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            trailing if trailing is not None else ft.Container(),
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    return ft.Container(
        content=ft.Column(
            controls=[header_row, content],
            spacing=8,
            tight=not expand,
            expand=expand,
        ),
        bgcolor=pal.surface,
        border=ft.Border.all(1, pal.border),
        border_radius=ft.BorderRadius.all(12),
        padding=padding,
        expand=expand,
    )


# ---------------------------------------------------------------------------
# Main PSATSim Application Controller
# ---------------------------------------------------------------------------
class PSATSimApp:
    def __init__(self, page: ft.Page, base_dir: Path) -> None:
        self.page = page
        self.base_dir = base_dir
        self.traces = generate_sample_traces(base_dir / "traces")
        self.config = SimConfig()
        self.sim = PSATSimulator(self.config, base_dir=base_dir)

        self.dark_mode = False
        self.pal = Palette(dark=False)
        self.playing = False
        self.play_delay_sec = 0.35
        self.show_reg_map = True
        self.show_rename_table = True
        self.uploaded_traces: dict[str, list[TraceInstruction]] = {}
        self.active_custom_trace: list[TraceInstruction] | None = None

        self.file_picker = ft.FilePicker()
        if hasattr(self.page, "services"):
            self.page.services.append(self.file_picker)

        self._setup_page()
        self._build_layout()
        self.refresh_ui()

    def _setup_page(self) -> None:
        self.page.title = "PSATSim — Superscalar Power & Performance Simulator"
        self.page.theme_mode = ft.ThemeMode.LIGHT
        self.page.theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)
        self.page.bgcolor = self.pal.bg
        self.page.padding = 12
        self.page.window.width = 1440
        self.page.window.height = 920
        self.page.window.min_width = 1080
        self.page.window.min_height = 700

    def _notify(self, message: str) -> None:
        sb = ft.SnackBar(content=ft.Text(message), duration=2500)
        self.page.show_dialog(sb)

    # ------------------------------------------------------------------
    # Top-level Layout Containers (rebuilt on theme/refresh)
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.header_slot = ft.Container()
        self.kpi_slot = ft.Container()
        self.rob_slot = ft.Container(width=330)
        self.datapath_slot = ft.Container(expand=True)

        body = ft.Row(
            controls=[
                self.rob_slot,
                self.datapath_slot,
            ],
            spacing=12,
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
        )

        self.root_col = ft.Column(
            controls=[
                self.header_slot,
                self.kpi_slot,
                body,
            ],
            spacing=10,
            expand=True,
        )
        self.page.controls.clear()
        self.page.add(self.root_col)

    def refresh_ui(self) -> None:
        self.pal = Palette(dark=self.dark_mode)
        self.page.bgcolor = self.pal.bg
        self.page.theme_mode = ft.ThemeMode.DARK if self.dark_mode else ft.ThemeMode.LIGHT

        self.header_slot.content = self._render_header()
        self.kpi_slot.content = self._render_kpi_strip()
        self.rob_slot.content = self._render_rob_panel()
        self.datapath_slot.content = self._render_datapath()
        self.page.update()

    # ------------------------------------------------------------------
    # Header Bar & Playback Controls
    # ------------------------------------------------------------------
    def _render_header(self) -> ft.Container:
        pal = self.pal
        trace_name = Path(self.config.trace_file).name
        arch_summary = (
            f"{self.config.superscalar_factor}-Wide  •  "
            f"{self.config.eu_architecture} EU  •  "
            f"{self.config.rs_architecture} RSB  •  "
            f"{trace_name}"
        )

        speed_dd = ft.Dropdown(
            value=str(self.play_delay_sec),
            width=150,
            dense=True,
            text_size=13,
            content_padding=ft.Padding.symmetric(horizontal=10, vertical=4),
            options=[
                ft.dropdown.Option("0.7", "0.5× Slow"),
                ft.dropdown.Option("0.35", "1× Normal"),
                ft.dropdown.Option("0.15", "2.5× Fast"),
                ft.dropdown.Option("0.05", "6× Turbo"),
            ],
            on_select=self._on_speed_change,
        )

        play_btn = ft.FilledButton(
            content="Pause" if self.playing else "Play",
            icon=ft.Icons.PAUSE_ROUNDED if self.playing else ft.Icons.PLAY_ARROW_ROUNDED,
            on_click=self._on_toggle_play,
            disabled=self.sim.finished and not self.playing,
        )

        controls_row = ft.Row(
            controls=[
                ft.IconButton(
                    icon=ft.Icons.RESTART_ALT_ROUNDED,
                    tooltip="Reset simulation",
                    on_click=self._on_reset,
                ),
                ft.OutlinedButton(
                    content="Step +1",
                    icon=ft.Icons.SKIP_NEXT_ROUNDED,
                    on_click=lambda _: self._step_cycles(1),
                    disabled=self.sim.finished or self.playing,
                ),
                ft.OutlinedButton(
                    content="+10",
                    on_click=lambda _: self._step_cycles(10),
                    disabled=self.sim.finished or self.playing,
                ),
                play_btn,
                speed_dd,
                ft.OutlinedButton(
                    content="Run to End",
                    icon=ft.Icons.FAST_FORWARD_ROUNDED,
                    on_click=self._on_run_to_end,
                    disabled=self.sim.finished or self.playing,
                ),
                ft.VerticalDivider(width=8, color=pal.border),
                ft.FilledButton(
                    content="Configure",
                    icon=ft.Icons.TUNE_ROUNDED,
                    on_click=self._open_config_dialog,
                ),
                ft.OutlinedButton(
                    content="Results",
                    icon=ft.Icons.ASSESSMENT_ROUNDED,
                    on_click=lambda _: self._open_results_dialog(),
                ),
                ft.OutlinedButton(
                    content="Install Locally",
                    icon=ft.Icons.DOWNLOAD_ROUNDED,
                    tooltip="Run PSATSim natively on macOS, Windows, or Linux",
                    on_click=lambda _: self._open_install_dialog(),
                ),
                ft.IconButton(
                    icon=ft.Icons.LIGHT_MODE_ROUNDED if self.dark_mode else ft.Icons.DARK_MODE_ROUNDED,
                    tooltip="Toggle Light / Dark theme",
                    on_click=self._on_toggle_theme,
                ),
            ],
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            wrap=True,
        )

        brand = ft.Row(
            controls=[
                ft.Container(
                    content=ft.Icon(ft.Icons.MEMORY_ROUNDED, color="#FFFFFF", size=20),
                    width=36,
                    height=36,
                    border_radius=ft.BorderRadius.all(10),
                    bgcolor=pal.accent,
                    alignment=ft.Alignment.CENTER,
                ),
                ft.Column(
                    controls=[
                        ft.Text("PSATSim", size=17, weight=ft.FontWeight.W_800, color=pal.text),
                        ft.Text(arch_summary, size=11, color=pal.text_muted),
                    ],
                    spacing=0,
                    tight=True,
                ),
            ],
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        return ft.Container(
            content=ft.Row(
                controls=[brand, controls_row],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
            ),
            bgcolor=pal.surface,
            border=ft.Border.all(1, pal.border),
            border_radius=ft.BorderRadius.all(12),
            padding=ft.Padding.symmetric(horizontal=14, vertical=8),
        )

    # ------------------------------------------------------------------
    # Live Telemetry KPI Strip
    # ------------------------------------------------------------------
    def _render_kpi_strip(self) -> ft.Container:
        pal = self.pal
        s = self.sim

        def kpi(label: str, value: str, color: str | None = None) -> ft.Container:
            return ft.Container(
                content=ft.Column(
                    controls=[
                        ft.Text(label, size=10, color=pal.text_muted, weight=ft.FontWeight.W_600),
                        ft.Text(
                            value,
                            size=14,
                            weight=ft.FontWeight.W_800,
                            color=color or pal.text,
                            font_family="monospace",
                        ),
                    ],
                    spacing=1,
                    tight=True,
                ),
                bgcolor=pal.surface_alt,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(8),
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            )

        status_badge = ft.Container(
            content=ft.Text(
                "FINISHED" if s.finished else ("MISSPECULATING" if s.misspeculating_branch else "RUNNING"),
                size=10,
                weight=ft.FontWeight.W_700,
                color="#FFFFFF",
            ),
            bgcolor=(
                pal.success
                if s.finished
                else (pal.danger if s.misspeculating_branch else pal.accent)
            ),
            padding=ft.Padding.symmetric(horizontal=8, vertical=4),
            border_radius=ft.BorderRadius.all(8),
        )

        row = ft.Row(
            controls=[
                kpi("CYCLE", str(s.cycle)),
                kpi("COMMITTED", f"{s.committed_count} / {len(s.trace)}"),
                kpi("IPC", f"{s.ipc:.3f}", pal.accent),
                kpi("AVG POWER", f"{s.power.average_power_watts:.2f} W", pal.warning),
                kpi("FETCH LATENCY", str(s.fetch_latency), pal.danger if s.fetch_latency > 0 else pal.text),
                kpi("I-CACHE MISS", str(s.icache_misses)),
                kpi("D-CACHE MISS", str(s.dcache_misses)),
                kpi("BRANCHES", str(s.branches_encountered)),
                kpi(
                    "MISSPECULATED",
                    str(s.misspeculated_branches),
                    pal.danger if s.misspeculated_branches > 0 else pal.text,
                ),
                status_badge,
            ],
            spacing=8,
            wrap=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        prog = ft.ProgressBar(
            value=s.progress,
            height=4,
            color=pal.success if s.finished else pal.accent,
            bgcolor=pal.border,
            border_radius=ft.BorderRadius.all(4),
        )

        return ft.Container(
            content=ft.Column(controls=[row, prog], spacing=6, tight=True),
            bgcolor=pal.surface,
            border=ft.Border.all(1, pal.border),
            border_radius=ft.BorderRadius.all(12),
            padding=ft.Padding.symmetric(horizontal=12, vertical=8),
        )

    # ------------------------------------------------------------------
    # Left Pane: Reorder Buffer (ROB)
    # ------------------------------------------------------------------
    def _render_rob_panel(self) -> ft.Container:
        pal = self.pal
        rows: list[ft.Control] = []

        # Column headers
        rows.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        ft.Text("#", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=46),
                        ft.Text("OPCODE", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=54),
                        ft.Text("DEST", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=40),
                        ft.Text("SRC1", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=40),
                        ft.Text("SRC2", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=40),
                        ft.Text("ST", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=22),
                    ],
                    spacing=4,
                ),
                padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                bgcolor=pal.surface_alt,
                border_radius=ft.BorderRadius.all(6),
            )
        )

        total_slots = self.config.reorder_entries
        for idx in range(total_slots):
            if idx < len(self.sim.rob):
                ins = self.sim.rob[idx]
                st_color = (
                    pal.danger
                    if ins.misspeculated
                    else (pal.success if ins.completed else (pal.accent if ins.executing else pal.warning))
                )
                st_tip = (
                    "Misspeculated"
                    if ins.misspeculated
                    else ("Ready to commit" if ins.completed else ("Executing" if ins.executing else "Waiting"))
                )
                row_bg = pal.misspec_tint if ins.misspeculated else pal.surface
                ts = _text_style(ins.misspeculated)
                rows.append(
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                make_serial_badge(ins, pal, uncolor_if_completed=True, width=46, height=22),
                                ft.Text(
                                    ins.opcode,
                                    size=11,
                                    weight=ft.FontWeight.W_600,
                                    color=pal.text,
                                    width=54,
                                    font_family="monospace",
                                    style=ts,
                                    no_wrap=True,
                                ),
                                ft.Text(
                                    ins.dest or "",
                                    size=11,
                                    color=pal.text,
                                    width=40,
                                    font_family="monospace",
                                    style=ts,
                                    no_wrap=True,
                                ),
                                ft.Text(
                                    ins.src1 or "",
                                    size=11,
                                    color=pal.text_muted,
                                    width=40,
                                    font_family="monospace",
                                    style=ts,
                                    no_wrap=True,
                                ),
                                ft.Text(
                                    ins.src2 or "",
                                    size=11,
                                    color=pal.text_muted,
                                    width=40,
                                    font_family="monospace",
                                    style=ts,
                                    no_wrap=True,
                                ),
                                ft.Container(
                                    width=10,
                                    height=10,
                                    border_radius=ft.BorderRadius.all(5),
                                    bgcolor=st_color,
                                    tooltip=st_tip,
                                ),
                            ],
                            spacing=4,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        bgcolor=row_bg,
                        border=ft.Border.all(
                            1, pal.misspec_border if ins.misspeculated else pal.border
                        ),
                        border_radius=ft.BorderRadius.all(6),
                        padding=ft.Padding.symmetric(horizontal=6, vertical=3),
                        tooltip=ins.tooltip_text(),
                    )
                )
            else:
                rows.append(
                    ft.Container(
                        height=28,
                        bgcolor=pal.empty_cell,
                        border=ft.Border.all(1, pal.border),
                        border_radius=ft.BorderRadius.all(6),
                    )
                )

        legend = ft.Row(
            controls=[
                self._legend_dot(pal.warning, "Wait"),
                self._legend_dot(pal.accent, "Exec"),
                self._legend_dot(pal.success, "Done"),
                self._legend_dot(pal.danger, "Misspec"),
            ],
            spacing=10,
            alignment=ft.MainAxisAlignment.SPACE_AROUND,
        )

        content = ft.Column(
            controls=[
                ft.Column(controls=rows, spacing=3, scroll=ft.ScrollMode.AUTO, expand=True),
                ft.Divider(height=1, color=pal.border),
                legend,
            ],
            spacing=6,
            expand=True,
        )
        return make_section_card(
            title="Reorder Buffer (ROB)",
            subtitle=f"{len(self.sim.rob)} / {total_slots}",
            content=content,
            pal=pal,
            expand=True,
        )

    def _legend_dot(self, color: str, label: str) -> ft.Row:
        return ft.Row(
            controls=[
                ft.Container(width=8, height=8, border_radius=ft.BorderRadius.all(4), bgcolor=color),
                ft.Text(label, size=10, color=self.pal.text_muted),
            ],
            spacing=4,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

    # ------------------------------------------------------------------
    # Right Pane: Full Datapath (Front End -> RegMap -> Rename -> Core -> Commit)
    # ------------------------------------------------------------------
    def _render_datapath(self) -> ft.Column:
        sections: list[ft.Control] = [
            self._render_frontend_card(),
            self._render_register_mappings_card(),
            self._render_rename_table_card(),
            self._render_execution_core_card(),
            self._render_commit_card(),
        ]
        return ft.Column(
            controls=sections,
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

    def _render_frontend_card(self) -> ft.Container:
        pal = self.pal
        w = self.config.superscalar_factor

        def stage_row(name: str, items: list[Instruction], show_regs: bool = False) -> ft.Row:
            slots: list[ft.Control] = []
            for idx in range(w):
                if idx < len(items):
                    ins = items[idx]
                    ts = _text_style(ins.misspeculated)
                    op_row = ft.Row(
                        controls=[
                            make_serial_badge(ins, pal, uncolor_if_completed=False, width=44, height=22),
                            ft.Text(
                                ins.opcode,
                                size=12,
                                weight=ft.FontWeight.W_700,
                                color=pal.text,
                                font_family="monospace",
                                style=ts,
                                no_wrap=True,
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    )
                    inner: list[ft.Control] = [op_row]
                    if show_regs:
                        reg_str = "  ".join(x for x in (ins.dest, ins.src1, ins.src2) if x)
                        inner.append(
                            ft.Text(
                                reg_str or "-",
                                size=10,
                                color=pal.text_muted,
                                font_family="monospace",
                                style=ts,
                                no_wrap=True,
                            )
                        )
                    slots.append(
                        ft.Container(
                            content=ft.Column(controls=inner, spacing=2, tight=True),
                            bgcolor=pal.misspec_tint if ins.misspeculated else pal.surface_alt,
                            border=ft.Border.all(
                                1.2 if ins.misspeculated else 1,
                                pal.misspec_border if ins.misspeculated else pal.border,
                            ),
                            border_radius=ft.BorderRadius.all(8),
                            padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                            expand=True,
                            tooltip=ins.tooltip_text(),
                        )
                    )
                else:
                    slots.append(
                        ft.Container(
                            height=44 if show_regs else 32,
                            bgcolor=pal.empty_cell,
                            border=ft.Border.all(1, pal.border),
                            border_radius=ft.BorderRadius.all(8),
                            expand=True,
                        )
                    )

            return ft.Row(
                controls=[
                    ft.Text(name, size=11, weight=ft.FontWeight.W_700, color=pal.text_muted, width=68),
                    ft.Row(controls=slots, spacing=6, expand=True),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

        body = ft.Column(
            controls=[
                stage_row("Fetch", self.sim.fetch_stage, show_regs=False),
                stage_row("Decode", self.sim.decode_stage, show_regs=False),
                stage_row("Dispatch", self.sim.dispatch_stage, show_regs=True),
            ],
            spacing=6,
            tight=True,
        )
        return make_section_card(
            title="In-Order Front End",
            subtitle=f"Width {w}",
            content=body,
            pal=pal,
        )

    def _render_register_mappings_card(self) -> ft.Container:
        pal = self.pal
        toggle_btn = ft.IconButton(
            icon=ft.Icons.EXPAND_LESS_ROUNDED if self.show_reg_map else ft.Icons.EXPAND_MORE_ROUNDED,
            icon_size=18,
            tooltip="Minimize / Expand Register Mappings",
            on_click=self._on_toggle_reg_map,
        )

        if not self.show_reg_map:
            return make_section_card(
                title="Register Mappings",
                subtitle=f"{len(self.sim.reg_map)} active",
                trailing=toggle_btn,
                content=ft.Container(height=0),
                pal=pal,
            )

        def reg_cell(reg_name: str) -> ft.Container:
            prod = self.sim.reg_map.get(reg_name)
            if prod is not None:
                use_col = not prod.completed
                bg = prod.bg_color if use_col else pal.ready_bg
                fg = prod.fg_color if use_col else pal.text
                return ft.Container(
                    content=ft.Text(
                        str(prod.serial),
                        size=10,
                        weight=ft.FontWeight.BOLD,
                        color=fg,
                        font_family="monospace",
                        style=_text_style(prod.misspeculated),
                    ),
                    height=22,
                    expand=True,
                    alignment=ft.Alignment.CENTER,
                    bgcolor=bg,
                    border=ft.Border.all(
                        1.2 if prod.misspeculated else 1,
                        pal.misspec_border if prod.misspeculated else (prod.bg_color if use_col else pal.ready_border),
                    ),
                    border_radius=ft.BorderRadius.all(4),
                    tooltip=f"{reg_name} <- {prod.tooltip_text()}",
                )
            return ft.Container(
                height=22,
                expand=True,
                bgcolor=pal.empty_cell,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(4),
                tooltip=f"{reg_name} (architectural)",
            )

        hex_header = ft.Row(
            controls=[ft.Text("", width=48)]
            + [
                ft.Container(
                    content=ft.Text(f"{i:X}", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted),
                    expand=True,
                    alignment=ft.Alignment.CENTER,
                )
                for i in range(16)
            ],
            spacing=3,
        )

        def bank_row(label: str, prefix: str, offset: int) -> ft.Row:
            return ft.Row(
                controls=[ft.Text(label, size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=48)]
                + [reg_cell(f"{prefix}{offset + i}") for i in range(16)],
                spacing=3,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

        special_row = ft.Row(
            controls=[
                ft.Text("HI_LO", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=48),
                ft.Container(content=reg_cell("HI_LO"), width=64),
                ft.Container(width=16),
                ft.Text("FCC", size=10, weight=ft.FontWeight.W_700, color=pal.text_muted, width=34),
                ft.Container(content=reg_cell("FCC"), width=64),
            ],
            spacing=4,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        body = ft.Column(
            controls=[
                hex_header,
                bank_row("GPR 0", "R", 0),
                bank_row("GPR 1", "R", 16),
                bank_row("FPR 0", "F", 0),
                bank_row("FPR 1", "F", 16),
                special_row,
            ],
            spacing=3,
            tight=True,
        )
        return make_section_card(
            title="Register Mappings",
            subtitle=f"{len(self.sim.reg_map)} active",
            trailing=toggle_btn,
            content=body,
            pal=pal,
        )

    def _render_rename_table_card(self) -> ft.Container:
        pal = self.pal
        used = sum(1 for x in self.sim.rename_table if x is not None)
        toggle_btn = ft.IconButton(
            icon=ft.Icons.EXPAND_LESS_ROUNDED if self.show_rename_table else ft.Icons.EXPAND_MORE_ROUNDED,
            icon_size=18,
            tooltip="Minimize / Expand Rename Table",
            on_click=self._on_toggle_rename_table,
        )

        if not self.show_rename_table:
            return make_section_card(
                title="Rename Table",
                subtitle=f"{used} / {self.config.rename_entries}",
                trailing=toggle_btn,
                content=ft.Container(height=0),
                pal=pal,
            )

        # Show up to 32 slots cleanly in rows of 8 (or all if <= 32, with note if > 32)
        visible_count = min(len(self.sim.rename_table), 32)
        grid_rows: list[ft.Control] = []
        for start in range(0, visible_count, 8):
            row_cells: list[ft.Control] = []
            for idx in range(start, min(start + 8, visible_count)):
                ins = self.sim.rename_table[idx]
                if ins is not None:
                    use_col = not ins.completed
                    bg = ins.bg_color if use_col else pal.ready_bg
                    fg = ins.fg_color if use_col else pal.text
                    val_ctrl = ft.Container(
                        content=ft.Text(
                            str(ins.serial),
                            size=10,
                            weight=ft.FontWeight.BOLD,
                            color=fg,
                            font_family="monospace",
                            style=_text_style(ins.misspeculated),
                        ),
                        bgcolor=bg,
                        border=ft.Border.all(
                            1.2 if ins.misspeculated else 1,
                            pal.misspec_border if ins.misspeculated else (ins.bg_color if use_col else pal.ready_border),
                        ),
                        border_radius=ft.BorderRadius.all(4),
                        alignment=ft.Alignment.CENTER,
                        expand=True,
                        height=22,
                        tooltip=ins.tooltip_text(),
                    )
                else:
                    val_ctrl = ft.Container(
                        bgcolor=pal.empty_cell,
                        border=ft.Border.all(1, pal.border),
                        border_radius=ft.BorderRadius.all(4),
                        expand=True,
                        height=22,
                    )

                row_cells.append(
                    ft.Row(
                        controls=[
                            ft.Text(str(idx), size=10, color=pal.text_muted, width=18, text_align=ft.TextAlign.RIGHT),
                            val_ctrl,
                        ],
                        spacing=3,
                        expand=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    )
                )
            grid_rows.append(ft.Row(controls=row_cells, spacing=6))

        if len(self.sim.rename_table) > visible_count:
            grid_rows.append(
                ft.Text(
                    f"Showing first {visible_count} of {len(self.sim.rename_table)} rename entries ({used} occupied).",
                    size=10,
                    color=pal.text_muted,
                )
            )

        return make_section_card(
            title="Rename Table",
            subtitle=f"{used} / {self.config.rename_entries}",
            trailing=toggle_btn,
            content=ft.Column(controls=grid_rows, spacing=4, tight=True),
            pal=pal,
        )

    # ------------------------------------------------------------------
    # Out-of-Order Execution Core (RSBs + Execution Units)
    # ------------------------------------------------------------------
    def _render_rs_slot(self, ins: Instruction | None) -> ft.Container:
        """Render a single Reservation Station slot with opcode + color-coded producer dependencies."""
        pal = self.pal
        if ins is None:
            return ft.Container(
                height=44,
                bgcolor=pal.empty_cell,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(6),
            )

        def dep_chip(raw_reg: str | None, producer: Instruction | None) -> ft.Container:
            if producer is not None:
                waiting = not (producer.completed or producer.committed)
                bg = producer.bg_color if waiting else pal.ready_bg
                fg = producer.fg_color if waiting else pal.text
                return ft.Container(
                    content=ft.Text(
                        str(producer.serial),
                        size=9,
                        weight=ft.FontWeight.BOLD,
                        color=fg,
                        font_family="monospace",
                        style=_text_style(producer.misspeculated),
                    ),
                    bgcolor=bg,
                    border=ft.Border.all(1, producer.bg_color if waiting else pal.ready_border),
                    border_radius=ft.BorderRadius.all(4),
                    alignment=ft.Alignment.CENTER,
                    height=18,
                    expand=True,
                    tooltip=f"Producer #{producer.serial} ({'WAITING' if waiting else 'READY'})",
                )
            return ft.Container(
                content=ft.Text(
                    raw_reg or "-",
                    size=9,
                    color=pal.text_muted,
                    font_family="monospace",
                    no_wrap=True,
                ),
                bgcolor=pal.surface,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(4),
                alignment=ft.Alignment.CENTER,
                height=18,
                expand=True,
            )

        op_chip = ft.Container(
            content=ft.Text(
                f"{ins.opcode}",
                size=10,
                weight=ft.FontWeight.W_700,
                color=ins.fg_color,
                font_family="monospace",
                style=_text_style(ins.misspeculated),
                no_wrap=True,
            ),
            bgcolor=ins.bg_color,
            border_radius=ft.BorderRadius.all(4),
            alignment=ft.Alignment.CENTER,
            height=18,
            padding=ft.Padding.symmetric(horizontal=4),
        )

        return ft.Container(
            content=ft.Column(
                controls=[
                    op_chip,
                    ft.Row(
                        controls=[
                            dep_chip(ins.src1, ins.src1_producer),
                            dep_chip(ins.src2, ins.src2_producer),
                        ],
                        spacing=3,
                    ),
                ],
                spacing=3,
                tight=True,
            ),
            bgcolor=pal.misspec_tint if ins.misspeculated else pal.surface_alt,
            border=ft.Border.all(1.3 if ins.misspeculated else 1, pal.misspec_border if ins.misspeculated else pal.border),
            border_radius=ft.BorderRadius.all(6),
            padding=3,
            tooltip=ins.tooltip_text(),
        )

    def _render_eu_column(self, eu: ExecutionUnit, rsb: ReservationBuffer | None, max_stages: int) -> ft.Container:
        """Render an Execution Unit column (optionally with its distributed RSB above it)."""
        pal = self.pal
        items: list[ft.Control] = [
            ft.Container(
                content=ft.Text(
                    eu.label,
                    size=11,
                    weight=ft.FontWeight.W_700,
                    color=pal.text,
                    no_wrap=True,
                ),
                alignment=ft.Alignment.CENTER,
                padding=ft.Padding.only(bottom=2),
            )
        ]

        if rsb is not None:
            for slot in rsb.slots:
                items.append(self._render_rs_slot(slot))
            items.append(ft.Divider(height=4, color=pal.border))

        for stage_idx in range(max_stages):
            if stage_idx < len(eu.stages):
                ins = eu.stages[stage_idx]
                is_last = stage_idx == len(eu.stages) - 1
                if ins is not None:
                    extra = f" ({ins.remaining_cycles}c)" if (is_last and ins.remaining_cycles > 1) else ""
                    miss_tag = " D-MISS" if (is_last and eu.stalled_on_dcache) else ""
                    items.append(
                        ft.Container(
                            content=ft.Text(
                                f"{ins.serial}{extra}{miss_tag}",
                                size=10,
                                weight=ft.FontWeight.BOLD,
                                color=ins.fg_color,
                                font_family="monospace",
                                style=_text_style(ins.misspeculated),
                                no_wrap=True,
                            ),
                            height=26,
                            alignment=ft.Alignment.CENTER,
                            bgcolor=ins.bg_color,
                            border=ft.Border.all(
                                1.5 if (ins.misspeculated or (is_last and eu.stalled_on_dcache)) else 1,
                                pal.misspec_border if (ins.misspeculated or (is_last and eu.stalled_on_dcache)) else ins.bg_color,
                            ),
                            border_radius=ft.BorderRadius.all(6),
                            tooltip=ins.tooltip_text(),
                        )
                    )
                else:
                    items.append(
                        ft.Container(
                            content=ft.Text(f"Exec {stage_idx + 1}", size=9, color=pal.text_muted),
                            height=26,
                            alignment=ft.Alignment.CENTER,
                            bgcolor=pal.empty_cell,
                            border=ft.Border.all(1, pal.border),
                            border_radius=ft.BorderRadius.all(6),
                        )
                    )
            else:
                items.append(ft.Container(height=26))

        return ft.Container(
            content=ft.Column(controls=items, spacing=4, tight=True),
            bgcolor=pal.surface_alt,
            border=ft.Border.all(1, pal.border),
            border_radius=ft.BorderRadius.all(8),
            padding=6,
            expand=True,
            min_width=92,
        )

    def _render_execution_core_card(self) -> ft.Container:
        pal = self.pal
        rs_arch = self.config.rs_architecture
        max_stages = max((len(eu.stages) for eu in self.sim.exec_units), default=1)
        total_rs = sum(r.capacity for r in self.sim.rs_buffers)
        used_rs = sum(r.occupied_count() for r in self.sim.rs_buffers)

        if rs_arch == "Distributed":
            cols = [
                self._render_eu_column(eu, self.sim.rs_buffers[eu.rs_buffer_id], max_stages)
                for eu in self.sim.exec_units
            ]
            body: ft.Control = ft.Row(
                controls=cols,
                spacing=6,
                scroll=ft.ScrollMode.AUTO,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )

        elif rs_arch == "Hybrid":
            # Group EUs by shared RSB
            groups: list[ft.Control] = []
            for rsb in self.sim.rs_buffers:
                group_eus = [eu for eu in self.sim.exec_units if eu.rs_buffer_id == rsb.buffer_id]
                rs_row = ft.Row(
                    controls=[ft.Container(content=self._render_rs_slot(s), expand=True) for s in rsb.slots],
                    spacing=4,
                )
                eu_row = ft.Row(
                    controls=[self._render_eu_column(eu, None, max_stages) for eu in group_eus],
                    spacing=4,
                )
                groups.append(
                    ft.Container(
                        content=ft.Column(
                            controls=[
                                ft.Text(rsb.label, size=11, weight=ft.FontWeight.W_700, color=pal.accent),
                                rs_row,
                                eu_row,
                            ],
                            spacing=6,
                            tight=True,
                        ),
                        bgcolor=pal.surface,
                        border=ft.Border.all(1, pal.border),
                        border_radius=ft.BorderRadius.all(8),
                        padding=6,
                        expand=max(1, len(group_eus)),
                        min_width=140 * max(1, len(group_eus)),
                    )
                )
            body = ft.Row(
                controls=groups,
                spacing=8,
                scroll=ft.ScrollMode.AUTO,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )

        else:  # Centralized RSB above all EUs
            central_rsb = self.sim.rs_buffers[0]
            rs_cells = [
                ft.Container(content=self._render_rs_slot(s), width=110)
                for s in central_rsb.slots
            ]
            rs_panel = ft.Container(
                content=ft.Column(
                    controls=[
                        ft.Text(
                            f"Centralized Reservation Station Buffer ({central_rsb.occupied_count()} / {central_rsb.capacity})",
                            size=11,
                            weight=ft.FontWeight.W_700,
                            color=pal.accent,
                        ),
                        ft.Row(controls=rs_cells, spacing=4, wrap=True),
                    ],
                    spacing=6,
                    tight=True,
                ),
                bgcolor=pal.surface_alt,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(8),
                padding=8,
            )
            eu_row = ft.Row(
                controls=[self._render_eu_column(eu, None, max_stages) for eu in self.sim.exec_units],
                spacing=6,
                scroll=ft.ScrollMode.AUTO,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
            body = ft.Column(controls=[rs_panel, eu_row], spacing=8, tight=True)

        return make_section_card(
            title="Out-of-Order Execution Core",
            subtitle=f"{self.config.eu_architecture} EU  •  {rs_arch} RSB ({used_rs}/{total_rs})",
            content=body,
            pal=pal,
        )

    def _render_commit_card(self) -> ft.Container:
        pal = self.pal
        w = self.config.superscalar_factor
        slots: list[ft.Control] = []
        for idx in range(w):
            if idx < len(self.sim.last_committed):
                ins = self.sim.last_committed[idx]
                slots.append(
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                make_serial_badge(ins, pal, uncolor_if_completed=False, width=46, height=22),
                                ft.Text(
                                    ins.opcode,
                                    size=12,
                                    weight=ft.FontWeight.W_700,
                                    color=pal.text,
                                    font_family="monospace",
                                ),
                                ft.Icon(ft.Icons.CHECK_CIRCLE_ROUNDED, size=14, color=pal.success),
                            ],
                            spacing=6,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        bgcolor=pal.surface_alt,
                        border=ft.Border.all(1, pal.success),
                        border_radius=ft.BorderRadius.all(8),
                        padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                        expand=True,
                    )
                )
            else:
                slots.append(
                    ft.Container(
                        height=32,
                        bgcolor=pal.empty_cell,
                        border=ft.Border.all(1, pal.border),
                        border_radius=ft.BorderRadius.all(8),
                        expand=True,
                    )
                )

        return make_section_card(
            title="In-Order Commit Back End",
            subtitle=f"{len(self.sim.last_committed)} / {w} retiring",
            content=ft.Row(controls=slots, spacing=6),
            pal=pal,
        )

    # ------------------------------------------------------------------
    # Playback & Interaction Handlers
    # ------------------------------------------------------------------
    def _step_cycles(self, n: int) -> None:
        self.sim.step_n(n)
        self.refresh_ui()
        if self.sim.finished:
            self._open_results_dialog()

    def _on_reset(self, _e) -> None:
        self.playing = False
        self.sim.reset(custom_trace=self.active_custom_trace)
        self.refresh_ui()

    def _on_run_to_end(self, _e) -> None:
        self.playing = False
        if self.sim.finished:
            self._open_results_dialog()
            return
        self.page.run_task(self._run_to_end_async)

    async def _run_to_end_async(self) -> None:
        """Run simulation in chunks so browser / Pyodide tabs stay responsive."""
        while not self.sim.finished:
            self.sim.step_n(2000)
            await asyncio.sleep(0)
        self.refresh_ui()
        self._open_results_dialog()

    def _on_speed_change(self, e) -> None:
        try:
            self.play_delay_sec = float(e.control.value)
        except (TypeError, ValueError):
            self.play_delay_sec = 0.35

    def _on_toggle_play(self, _e) -> None:
        if self.playing:
            self.playing = False
            self.refresh_ui()
        else:
            if self.sim.finished:
                return
            self.playing = True
            self.refresh_ui()
            self.page.run_task(self._play_loop)

    async def _play_loop(self) -> None:
        while self.playing and not self.sim.finished:
            self.sim.step()
            self.refresh_ui()
            await asyncio.sleep(self.play_delay_sec)
        if self.sim.finished and self.playing:
            self.playing = False
            self.refresh_ui()
            self._open_results_dialog()

    def _on_toggle_theme(self, _e) -> None:
        self.dark_mode = not self.dark_mode
        self.refresh_ui()

    def _on_toggle_reg_map(self, _e) -> None:
        self.show_reg_map = not self.show_reg_map
        self.refresh_ui()

    def _on_toggle_rename_table(self, _e) -> None:
        self.show_rename_table = not self.show_rename_table
        self.refresh_ui()

    # ------------------------------------------------------------------
    # Install Locally Modal (macOS / Windows / Linux)
    # ------------------------------------------------------------------
    def _open_install_dialog(self) -> None:
        pal = self.pal
        repo_url = "https://github.com/gleatd01/PSATsim"

        unix_cmds = (
            "git clone https://github.com/gleatd01/PSATsim.git\n"
            "cd PSATsim\n"
            "python3 -m venv .venv\n"
            "source .venv/bin/activate\n"
            "pip install -r requirements-local.txt\n"
            "python3 main.py"
        )
        win_cmds = (
            "git clone https://github.com/gleatd01/PSATsim.git\n"
            "cd PSATsim\n"
            "python -m venv .venv\n"
            ".venv\\Scripts\\activate\n"
            "pip install -r requirements-local.txt\n"
            "python main.py"
        )

        def cmd_box(title: str, cmds: str) -> ft.Column:
            return ft.Column(
                controls=[
                    ft.Text(title, size=12, weight=ft.FontWeight.W_700, color=pal.text),
                    ft.TextField(
                        value=cmds,
                        multiline=True,
                        read_only=True,
                        dense=True,
                        text_style=ft.TextStyle(font_family="monospace", size=11),
                    ),
                ],
                spacing=4,
                tight=True,
            )

        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Row(
                controls=[
                    ft.Icon(ft.Icons.DOWNLOAD_ROUNDED, color=pal.accent),
                    ft.Text("Install & Run PSATSim Locally", weight=ft.FontWeight.W_800),
                ],
                spacing=8,
            ),
            content=ft.Container(
                width=500,
                content=ft.Column(
                    controls=[
                        ft.Text(
                            "Run PSATSim natively on macOS, Windows, or Linux for faster execution "
                            "on full 100k+ instruction SPEC traces (Python 3.10+ required).",
                            size=12,
                            color=pal.text_muted,
                        ),
                        cmd_box("macOS / Linux", unix_cmds),
                        cmd_box("Windows (PowerShell / CMD)", win_cmds),
                        ft.Text(
                            "Tip: Add --web to launch in your local browser instead of the native desktop window.",
                            size=11,
                            italic=True,
                            color=pal.text_muted,
                        ),
                    ],
                    spacing=10,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                ),
            ),
            actions=[
                ft.OutlinedButton(
                    content="Open GitHub Repo",
                    icon=ft.Icons.OPEN_IN_NEW_ROUNDED,
                    url=repo_url,
                ),
                ft.FilledButton(content="Close", on_click=lambda _: self.page.pop_dialog()),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dlg)

    # ------------------------------------------------------------------
    # Results Modal (Figure 1 + Wattch Power Breakdown)
    # ------------------------------------------------------------------
    def _open_results_dialog(self) -> None:
        pal = self.pal
        s = self.sim
        avg_w = s.power.average_power_watts
        breakdown = s.power.component_power_watts()
        total_w = max(1e-6, sum(breakdown.values()))

        def stat_row(label: str, value: str, highlight: bool = False) -> ft.Row:
            return ft.Row(
                controls=[
                    ft.Text(label, size=13, color=pal.text_muted),
                    ft.Text(
                        value,
                        size=14 if highlight else 13,
                        weight=ft.FontWeight.W_800 if highlight else ft.FontWeight.W_600,
                        color=pal.accent if highlight else pal.text,
                        font_family="monospace",
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            )

        bar_rows: list[ft.Control] = []
        bar_colors = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899", "#EF4444", "#8B5CF6"]
        for idx, (comp, watts) in enumerate(breakdown.items()):
            frac = min(1.0, watts / total_w)
            bar_rows.append(
                ft.Column(
                    controls=[
                        ft.Row(
                            controls=[
                                ft.Text(comp, size=11, color=pal.text),
                                ft.Text(
                                    f"{watts:.3f} W ({frac * 100:.1f}%)",
                                    size=11,
                                    color=pal.text_muted,
                                    font_family="monospace",
                                ),
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        ),
                        ft.ProgressBar(
                            value=frac,
                            height=6,
                            color=bar_colors[idx % len(bar_colors)],
                            bgcolor=pal.border,
                            border_radius=ft.BorderRadius.all(3),
                        ),
                    ],
                    spacing=2,
                    tight=True,
                )
            )

        def on_export(_e) -> None:
            xml_text = self.sim.to_output_xml_string()
            is_web = bool(getattr(self.page, "web", False))
            if not is_web:
                try:
                    out_path = self.sim.write_output_file()
                    self._notify(f"Saved results + XML config to {out_path.name}")
                    return
                except OSError:
                    pass
            # Browser / Pyodide fallback: show selectable XML output dialog
            xml_dlg = ft.AlertDialog(
                title=ft.Text("Simulation Output XML", weight=ft.FontWeight.W_700),
                content=ft.Container(
                    width=520,
                    height=360,
                    content=ft.TextField(
                        value=xml_text,
                        multiline=True,
                        read_only=True,
                        text_style=ft.TextStyle(font_family="monospace", size=11),
                        expand=True,
                    ),
                ),
                actions=[ft.FilledButton(content="Close", on_click=lambda _: self.page.pop_dialog())],
            )
            self.page.show_dialog(xml_dlg)

        def on_new_cfg(_e) -> None:
            self.page.pop_dialog()
            self._open_config_dialog(None)

        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Row(
                controls=[
                    ft.Icon(ft.Icons.ASSESSMENT_ROUNDED, color=pal.accent),
                    ft.Text("Simulation Results", weight=ft.FontWeight.W_800),
                ],
                spacing=8,
            ),
            content=ft.Container(
                width=460,
                content=ft.Column(
                    controls=[
                        ft.Container(
                            content=ft.Column(
                                controls=[
                                    stat_row("Instructions", str(s.committed_count)),
                                    stat_row("Cycles", str(s.cycle)),
                                    stat_row("Power", f"{avg_w:.4f} W", highlight=True),
                                    stat_row("IPC", f"{s.ipc:.5f}", highlight=True),
                                    stat_row("Execution Time", f"{s.execution_time_ns:.1f} ns"),
                                    ft.Text(
                                        f"(Cycle time = {CYCLE_TIME_NS:.5f} ns  •  350 nm Wattch model @ 600 MHz)",
                                        size=11,
                                        color=pal.text_muted,
                                        italic=True,
                                    ),
                                ],
                                spacing=5,
                                tight=True,
                            ),
                            bgcolor=pal.surface_alt,
                            border=ft.Border.all(1, pal.border),
                            border_radius=ft.BorderRadius.all(10),
                            padding=12,
                        ),
                        ft.Text("Dynamic Power Breakdown", size=12, weight=ft.FontWeight.W_700, color=pal.text),
                        ft.Column(controls=bar_rows, spacing=6, tight=True),
                    ],
                    spacing=10,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                ),
            ),
            actions=[
                ft.OutlinedButton(content="Export XML", icon=ft.Icons.SAVE_ALT_ROUNDED, on_click=on_export),
                ft.OutlinedButton(content="New Config", icon=ft.Icons.TUNE_ROUNDED, on_click=on_new_cfg),
                ft.FilledButton(content="Close", on_click=lambda _: self.page.pop_dialog()),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dlg)

    # ------------------------------------------------------------------
    # 3-Tab Processor Configuration Dialog (Figures 4, 5, 7)
    # ------------------------------------------------------------------
    def _open_config_dialog(self, _e) -> None:
        self.playing = False
        pal = self.pal
        c = self.config

        # --- General tab fields ---
        f_super = ft.TextField(label="Superscalar Factor (1-16)", value=str(c.superscalar_factor), dense=True)
        f_rename = ft.TextField(label="# of Rename Entries (1-512)", value=str(c.rename_entries), dense=True)
        f_rob = ft.TextField(label="# of Reorder Entries (1-512)", value=str(c.reorder_entries), dense=True)
        f_seed = ft.TextField(label="RNG Seed (reproducibility)", value=str(c.seed), dense=True)
        f_trace = ft.TextField(label="Trace file path (.tra)", value=c.trace_file, dense=True, expand=True)
        f_out = ft.TextField(label="Output file path", value=c.output_file, dense=True)

        trace_options = [
            ft.dropdown.Option(f"traces/{name}", name) for name in sorted(self.traces.keys())
        ]
        f_trace_preset = ft.Dropdown(
            label="Built-in trace",
            value=c.trace_file if any(o.key == c.trace_file for o in trace_options) else None,
            options=trace_options,
            dense=True,
            width=185,
            on_select=lambda e: setattr(f_trace, "value", e.control.value) or self.page.update(),
        )

        async def on_browse_trace(_ev) -> None:
            files = await self.file_picker.pick_files(
                dialog_title="Select or Upload PSATSim Trace File (.tra / .tra.gz)",
                file_type=ft.FilePickerFileType.CUSTOM,
                allowed_extensions=["tra", "gz", "txt"],
                allow_multiple=False,
                with_data=True,
            )
            if not files:
                return
            picked = files[0]
            try:
                if picked.bytes:
                    insns = parse_trace_bytes(picked.bytes, filename=picked.name)
                    key = f"uploaded/{picked.name}"
                    self.uploaded_traces[key] = insns
                    f_trace.value = key
                    f_trace_preset.value = None
                    self._notify(f"Uploaded {picked.name} ({len(insns):,} instructions)")
                elif picked.path:
                    f_trace.value = picked.path
                    f_trace_preset.value = None
                    self._notify(f"Selected trace: {picked.name}")
            except Exception as err:
                self._notify(f"Could not read trace: {err}")
            self.page.update()

        btn_browse_trace = ft.OutlinedButton(
            content="Browse / Upload",
            icon=ft.Icons.UPLOAD_FILE_ROUNDED,
            on_click=on_browse_trace,
        )

        # --- Execution tab fields ---
        f_eu_arch = ft.Dropdown(
            label="Execution Unit Architecture",
            value=c.eu_architecture,
            options=[ft.dropdown.Option(x, x) for x in EU_ARCHITECTURES],
            dense=True,
        )
        f_rs_arch = ft.Dropdown(
            label="Reservation Architecture",
            value=c.rs_architecture,
            options=[ft.dropdown.Option(x, x) for x in RS_ARCHITECTURES],
            dense=True,
        )
        f_rs_buf = ft.TextField(label="# of Reservation Stations per Buffer (1-16)", value=str(c.rs_per_buffer), dense=True)

        unit_fields: dict[str, ft.TextField] = {
            "alu_units": ft.TextField(label="# of ALU Units (1-8)", value=str(c.alu_units), dense=True),
            "integer_units": ft.TextField(label="# of Integer Execution Units (1-8)", value=str(c.integer_units), dense=True),
            "fp_units": ft.TextField(label="# of Floating Point Execution Units (1-8)", value=str(c.fp_units), dense=True),
            "iadd_units": ft.TextField(label="# of IAdd Units (1-8)", value=str(c.iadd_units), dense=True),
            "imult_units": ft.TextField(label="# of IMult Units (1-8)", value=str(c.imult_units), dense=True),
            "idiv_units": ft.TextField(label="# of IDiv Units (1-8)", value=str(c.idiv_units), dense=True),
            "fpadd_units": ft.TextField(label="# of FPAdd Units (1-8)", value=str(c.fpadd_units), dense=True),
            "fpmult_units": ft.TextField(label="# of FPMult Units (1-8)", value=str(c.fpmult_units), dense=True),
            "fpdiv_units": ft.TextField(label="# of FPDiv Units (1-8)", value=str(c.fpdiv_units), dense=True),
            "fpsqrt_units": ft.TextField(label="# of FPSqrt Units (1-8)", value=str(c.fpsqrt_units), dense=True),
            "branch_units": ft.TextField(label="# of Branch Execution Units (1-8)", value=str(c.branch_units), dense=True),
            "memory_units": ft.TextField(label="# of Memory Execution Units (1-8)", value=str(c.memory_units), dense=True),
            "load_units": ft.TextField(label="# of Load Units (1-8)", value=str(c.load_units), dense=True),
            "store_units": ft.TextField(label="# of Store Units (1-8)", value=str(c.store_units), dense=True),
        }
        eu_units_container = ft.Column(spacing=8, tight=True)

        def refresh_eu_fields(_e=None) -> None:
            arch = f_eu_arch.value or "Standard"
            if arch == "Simple":
                keys = ["alu_units", "branch_units", "memory_units"]
            elif arch == "Complex":
                keys = [
                    "iadd_units", "imult_units", "idiv_units",
                    "fpadd_units", "fpmult_units", "fpdiv_units", "fpsqrt_units",
                    "branch_units", "load_units", "store_units",
                ]
            else:
                keys = ["integer_units", "fp_units", "branch_units", "memory_units"]
            eu_units_container.controls = [unit_fields[k] for k in keys]
            if _e is not None:
                self.page.update()

        f_eu_arch.on_select = refresh_eu_fields
        refresh_eu_fields()

        # --- Memory / Branching tab fields ---
        f_mem_arch = ft.Dropdown(
            label="Memory Architecture",
            value=c.memory_architecture,
            options=[ft.dropdown.Option(x, x) for x in MEMORY_ARCHITECTURES],
            dense=True,
        )
        f_misspec = ft.Checkbox(label="Visualize Branch Misspeculation", value=c.branch_misspeculation)
        f_spec_acc = ft.TextField(label="% Speculative Accuracy", value=f"{c.speculative_accuracy:.1f}", dense=True)
        f_sys_lat = ft.TextField(label="System Memory Latency [Cycles]", value=str(c.system_mem_latency), dense=True)
        f_l1c_lat = ft.TextField(label="L1 Code Cache Latency [Cycles]", value=str(c.l1_code_latency), dense=True)
        f_l1c_hit = ft.TextField(label="% Hitrate for L1 Code Cache", value=f"{c.l1_code_hitrate:.1f}", dense=True)
        f_l1d_lat = ft.TextField(label="L1 Data Cache Latency [Cycles]", value=str(c.l1_data_latency), dense=True)
        f_l1d_hit = ft.TextField(label="% Hitrate for L1 Data Cache", value=f"{c.l1_data_hitrate:.1f}", dense=True)
        f_l2_lat = ft.TextField(label="L2 Unified Cache Latency [Cycles]", value=str(c.l2_latency), dense=True)
        f_l2_hit = ft.TextField(label="% Hitrate for L2 Cache", value=f"{c.l2_hitrate:.1f}", dense=True)

        mem_fields_container = ft.Column(spacing=8, tight=True)

        def refresh_mem_fields(_e=None) -> None:
            arch = f_mem_arch.value or "L1 and System"
            ctrls: list[ft.Control] = [f_misspec, f_spec_acc, f_sys_lat]
            if arch in ("L1 and System", "L1, L2, and System"):
                ctrls.extend([
                    ft.Row(controls=[ft.Container(f_l1c_lat, expand=True), ft.Container(f_l1c_hit, expand=True)], spacing=8),
                    ft.Row(controls=[ft.Container(f_l1d_lat, expand=True), ft.Container(f_l1d_hit, expand=True)], spacing=8),
                ])
            if arch == "L1, L2, and System":
                ctrls.append(
                    ft.Row(controls=[ft.Container(f_l2_lat, expand=True), ft.Container(f_l2_hit, expand=True)], spacing=8)
                )
            mem_fields_container.controls = ctrls
            if _e is not None:
                self.page.update()

        f_mem_arch.on_select = refresh_mem_fields
        refresh_mem_fields()

        # Tab pages
        tab_general = ft.Column(
            controls=[
                ft.Row(controls=[ft.Container(f_super, expand=True), ft.Container(f_seed, expand=True)], spacing=8),
                ft.Row(controls=[ft.Container(f_rename, expand=True), ft.Container(f_rob, expand=True)], spacing=8),
                ft.Row(
                    controls=[f_trace_preset, btn_browse_trace],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                f_trace,
                f_out,
            ],
            spacing=10,
            tight=True,
        )
        tab_execution = ft.Column(
            controls=[
                ft.Row(controls=[ft.Container(f_eu_arch, expand=True), ft.Container(f_rs_arch, expand=True)], spacing=8),
                f_rs_buf,
                ft.Divider(height=1, color=pal.border),
                eu_units_container,
            ],
            spacing=10,
            tight=True,
            scroll=ft.ScrollMode.AUTO,
        )
        tab_memory = ft.Column(
            controls=[f_mem_arch, mem_fields_container],
            spacing=10,
            tight=True,
        )

        active_tab = [0]
        tab_body = ft.Container(content=tab_general, padding=ft.Padding.only(top=10), height=360)
        tab_buttons: list[ft.Control] = []

        def select_tab(idx: int) -> None:
            active_tab[0] = idx
            tab_body.content = (tab_general, tab_execution, tab_memory)[idx]
            for i, btn in enumerate(tab_buttons):
                btn.bgcolor = pal.accent if i == idx else pal.surface_alt
                btn.content.color = "#FFFFFF" if i == idx else pal.text
            self.page.update()

        for i, title in enumerate(("General", "Execution", "Memory / Branching")):
            btn = ft.Container(
                content=ft.Text(title, size=12, weight=ft.FontWeight.W_700, color="#FFFFFF" if i == 0 else pal.text),
                bgcolor=pal.accent if i == 0 else pal.surface_alt,
                border=ft.Border.all(1, pal.border),
                border_radius=ft.BorderRadius.all(8),
                padding=ft.Padding.symmetric(horizontal=14, vertical=8),
                expand=True,
                alignment=ft.Alignment.CENTER,
                on_click=lambda _ev, idx=i: select_tab(idx),
            )
            tab_buttons.append(btn)

        def build_cfg_from_form() -> SimConfig:
            def _int(tf: ft.TextField, default: int) -> int:
                try:
                    return int(float(tf.value or default))
                except ValueError:
                    return default

            def _flt(tf: ft.TextField, default: float) -> float:
                try:
                    return float(tf.value or default)
                except ValueError:
                    return default

            new_cfg = SimConfig(
                superscalar_factor=_int(f_super, c.superscalar_factor),
                rename_entries=_int(f_rename, c.rename_entries),
                reorder_entries=_int(f_rob, c.reorder_entries),
                trace_file=(f_trace.value or c.trace_file).strip(),
                output_file=(f_out.value or c.output_file).strip(),
                seed=_int(f_seed, c.seed),
                eu_architecture=f_eu_arch.value or "Standard",
                rs_architecture=f_rs_arch.value or "Distributed",
                rs_per_buffer=_int(f_rs_buf, c.rs_per_buffer),
                alu_units=_int(unit_fields["alu_units"], c.alu_units),
                integer_units=_int(unit_fields["integer_units"], c.integer_units),
                fp_units=_int(unit_fields["fp_units"], c.fp_units),
                iadd_units=_int(unit_fields["iadd_units"], c.iadd_units),
                imult_units=_int(unit_fields["imult_units"], c.imult_units),
                idiv_units=_int(unit_fields["idiv_units"], c.idiv_units),
                fpadd_units=_int(unit_fields["fpadd_units"], c.fpadd_units),
                fpmult_units=_int(unit_fields["fpmult_units"], c.fpmult_units),
                fpdiv_units=_int(unit_fields["fpdiv_units"], c.fpdiv_units),
                fpsqrt_units=_int(unit_fields["fpsqrt_units"], c.fpsqrt_units),
                branch_units=_int(unit_fields["branch_units"], c.branch_units),
                memory_units=_int(unit_fields["memory_units"], c.memory_units),
                load_units=_int(unit_fields["load_units"], c.load_units),
                store_units=_int(unit_fields["store_units"], c.store_units),
                memory_architecture=f_mem_arch.value or "L1 and System",
                branch_misspeculation=bool(f_misspec.value),
                speculative_accuracy=_flt(f_spec_acc, c.speculative_accuracy),
                system_mem_latency=_int(f_sys_lat, c.system_mem_latency),
                l1_code_latency=_int(f_l1c_lat, c.l1_code_latency),
                l1_code_hitrate=_flt(f_l1c_hit, c.l1_code_hitrate),
                l1_data_latency=_int(f_l1d_lat, c.l1_data_latency),
                l1_data_hitrate=_flt(f_l1d_hit, c.l1_data_hitrate),
                l2_latency=_int(f_l2_lat, c.l2_latency),
                l2_hitrate=_flt(f_l2_hit, c.l2_hitrate),
            )
            return new_cfg.clamp()

        def on_save_xml(_ev) -> None:
            cfg = build_cfg_from_form()
            save_path = self.base_dir / "configs" / "psatsim_config.xml"
            cfg.save_xml(save_path)
            self._notify(f"Saved XML configuration to {save_path.relative_to(self.base_dir)}")

        def on_load_xml(_ev) -> None:
            load_path = self.base_dir / "configs" / "psatsim_config.xml"
            if not load_path.exists():
                load_path = self.base_dir / "configs" / "default_standard.xml"
            if load_path.exists():
                loaded = SimConfig.from_xml(load_path)
                self.config = loaded
                self.sim.reset(loaded)
                self.page.pop_dialog()
                self.refresh_ui()
                self._notify(f"Loaded XML configuration from {load_path.name}")
            else:
                self._notify("No saved XML configuration found in configs/")

        def on_apply(_ev) -> None:
            new_cfg = build_cfg_from_form()
            custom = self.uploaded_traces.get(new_cfg.trace_file)
            try:
                self.sim.reset(new_cfg, custom_trace=custom)
            except (ValueError, OSError) as err:
                self._notify(str(err))
                return
            self.config = new_cfg
            self.active_custom_trace = custom
            self.page.pop_dialog()
            self.refresh_ui()
            if not self.sim.trace:
                self._notify(f"Warning: trace file not found or empty ({new_cfg.trace_file})")
            else:
                self._notify(
                    f"Loaded {Path(new_cfg.trace_file).name} ({len(self.sim.trace):,} instructions) & reset simulation"
                )

        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Row(
                controls=[
                    ft.Icon(ft.Icons.TUNE_ROUNDED, color=pal.accent),
                    ft.Text("New Trace & Architecture Options", weight=ft.FontWeight.W_800),
                ],
                spacing=8,
            ),
            content=ft.Container(
                width=520,
                content=ft.Column(
                    controls=[
                        ft.Row(controls=tab_buttons, spacing=6),
                        tab_body,
                    ],
                    spacing=6,
                    tight=True,
                ),
            ),
            actions=[
                ft.OutlinedButton(content="Open XML", icon=ft.Icons.FOLDER_OPEN_ROUNDED, on_click=on_load_xml),
                ft.OutlinedButton(content="Save XML", icon=ft.Icons.SAVE_ROUNDED, on_click=on_save_xml),
                ft.TextButton(content="Cancel", on_click=lambda _: self.page.pop_dialog()),
                ft.FilledButton(content="Apply", icon=ft.Icons.CHECK_ROUNDED, on_click=on_apply),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dlg)


def run_app(base_dir: Path | None = None, web: bool = False) -> None:
    """Launch the PSATSim Flet application."""
    root = base_dir or Path(__file__).resolve().parent.parent

    def main(page: ft.Page) -> None:
        PSATSimApp(page, base_dir=root)

    view = ft.AppView.WEB_BROWSER if web else ft.AppView.FLET_APP
    ft.run(main, view=view)
