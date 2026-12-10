"""Secret (Teensy) — 10HP 3x6 panel (derived from SVG print template).

Product name "Secret" since 2026-12-10 (David: render it with Secret as the module name, for
the Secret video). The hardware ran the Chaos firmware until 2026-11-11 and the printed panel
on the module still reads TeensyChaos, with RATE, DEPTH and ASGN where this file now has the
Secret firmware's jobs for those controls (eurorack_modules
docs/TEENSY_CHAOS.md). The file was teensy_chaos.py until that day; the old lettering is in
git history under that name.

From the top the pots read TUNE, CHAOS, CHAR, TAME, the Alchemy Lab's order, and the jacks
beside them CHAOS, TAME, V/OCT, GATE: the Alchemy Lab's four inputs (David, 2026-12-10). That
is the firmware's source from the same day (eurorack_modules src/teensy_chaos/main.cpp);
before it the top two pots were CHAOS then TUNE and the second jack was a second pitch input.
Printables: exports/panels/teensy_secret_base.stl and teensy_secret_labels.stl.

This script was created by extracting the true panel rectangle and feature locations
from the provided KiCad/PCBNEW SVG output ("label template").

Key detail: the SVG viewBox uses units of 1/10000 inch.
- 1 SVG unit = 0.00254 mm

Geometry extracted:
- Panel outline rectangle: width ~50.448 mm, height ~128.388 mm (≈ 10HP, 3U)
- 3 columns x 6 rows of circular holes (Ø ~6.90 mm)
- 4 Eurorack mounting slots (7.0 mm x 3.2 mm) near the corners

Notes:
- Coordinates in this file follow the same convention as `n8synth_6HP.py`:
  XY origin at panel bottom-left, Z up.
- Labels/branding are scaffolded to match the existing workflow; you can update
  text strings and per-hole labels later when you decide which holes to remove
  and where the OLED cutout should go.

Run:
  ./.venv/bin/python panels/teensy_secret.py

Export the two printables:
  ./.venv/bin/python panels/teensy_secret.py --export-mode base   --stl-base exports/panels/teensy_secret_base.stl
  ./.venv/bin/python panels/teensy_secret.py --export-mode labels --stl-labels exports/panels/teensy_secret_labels.stl

Paper template (1:1):
  ./.venv/bin/python panels/teensy_secret.py --template-svg teensy_secret_template.svg
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from build123d import (
	Align,
	Box,
	BuildPart,
	BuildSketch,
	Circle,
	FontStyle,
	Location,
	Locations,
	Mode,
	Plane,
	Rectangle,
	SlotOverall,
	Text,
	extrude,
	export_step,
	export_stl,
)
from build123d.exporters import ExportDXF, ExportSVG
from ocp_vscode import Camera, show

ExportMode = Literal["combined", "base", "labels"]


def _ocp_port(default: int = 3939) -> int:
	try:
		raw = os.environ.get("OCP_VSCODE_PORT") or os.environ.get("OCP_PORT") or str(default)
		return int(raw)
	except ValueError:
		return default


# --- SVG extraction helpers -------------------------------------------------

SVG_UNIT_TO_MM = 0.00254  # 1/10000 inch -> mm

# Panel rectangle in SVG units (rect20228)
RECT_X_U = 9862.2051
RECT_Y_U = 9862.2031
RECT_W_U = 19861.91
RECT_H_U = 50546.559


def _u2mm(u: float) -> float:
	return u * SVG_UNIT_TO_MM


SVG_PANEL_W_MM = _u2mm(RECT_W_U)
SVG_PANEL_H_MM = _u2mm(RECT_H_U)


def _svg_to_panel_xy(cx_u: float, cy_u: float) -> tuple[float, float]:
	"""Convert SVG (cx,cy) in SVG units to panel XY in mm.

	SVG Y increases downward. Panel Y increases upward from bottom edge.
	"""

	x_mm = _u2mm(cx_u - RECT_X_U)
	y_mm = _u2mm((RECT_Y_U + RECT_H_U) - cy_u)
	return (x_mm, y_mm)


# Hole centers from SVG ellipses (layer "Panel Outline")
HOLE_CX_U = (13805.304, 19805.305, 25805.303)
HOLE_CY_U = (16536.588, 23335.805, 30134.988, 36934.203, 43733.395, 50532.605)

# Mounting slots extracted from the SVG path bounding coordinates.
# Left top slot path20273: x in [11437.014, 14192.919], y in [10393.873, 11654.177]
# Left bottom slot path20277: x in [11437.014, 14192.919], y in [58622.985, 59883.288]
# Right top slot path1918: x in [25414.255, 28170.16],  y in [10393.873, 11654.176]
# Right bottom slot path1920: x in [25434.625, 28190.53], y in [58622.985, 59883.288]
MOUNT_SLOTS_BOUNDS_U = (
	(11437.014, 14192.919, 10393.873, 11654.177),
	(11437.014, 14192.919, 58622.985, 59883.288),
	(25414.255, 28170.16, 10393.873, 11654.176),
	(25434.625, 28190.53, 58622.985, 59883.288),
)


def _slot_centers_and_size_mm() -> tuple[list[tuple[float, float]], float, float]:
	centers: list[tuple[float, float]] = []

	# Size is consistent across all 4 slots; compute from the first.
	x0, x1, y0, y1 = MOUNT_SLOTS_BOUNDS_U[0]
	slot_len = _u2mm(x1 - x0)  # overall length
	slot_w = _u2mm(y1 - y0)  # slot width

	for x0, x1, y0, y1 in MOUNT_SLOTS_BOUNDS_U:
		cx_u = (x0 + x1) / 2
		cy_u = (y0 + y1) / 2
		centers.append(_svg_to_panel_xy(cx_u, cy_u))

	return centers, slot_len, slot_w


def _text_local_offset(
	txt: str,
	*,
	font: str,
	style: FontStyle,
	font_size: float,
) -> tuple[float, float]:
	"""Compute offset to center text at the origin."""
	with BuildSketch(Plane.XY) as sk:
		Text(txt, font_size=font_size, font=font, font_style=style)
	bb = sk.sketch.bounding_box()
	ax = (bb.min.X + bb.max.X) / 2
	ay = (bb.min.Y + bb.max.Y) / 2
	return (-ax, -ay)


@dataclass(frozen=True)
class FaceplateParams:
	# Panel — 10HP/3U. Doepfer cuts 10 HP to 50.5 mm (nominal pitch is
	# 10 x 5.08 = 50.8, minus ~0.3 mm clearance so modules don't bind in a row).
	# The SVG-derived rectangle is slightly undersized (PCB/print template friendly),
	# so we center its features onto the standard panel.
	panel_w: float = 50.5
	panel_h: float = 128.5
	thickness: float = 2.0

	# Flip the module vertically (top/bottom swapped) - matches your note that the
	# designed module is "the other way up".
	flip_y: bool = True

	# Shift all content (holes + labels) up by this much so the bottom row
	# clears the rack rail. Mounting slots are NOT affected.
	content_y_offset: float = 2.0

	# Eurorack mounting (scripted, do not use SVG-derived slots)
	add_mount_slots: bool = True
	mount_slot_overall_len: float = 4.0
	mount_hole_d: float = 3.2
	# Standard-ish Eurorack slot centers for 10HP are close to the edges.
	# (The SVG-derived template had centers around x≈7.5mm and y≈3mm.)
	mount_x_from_left: float = 7.5
	mount_y_from_top: float = 3.0

	# Control holes
	hole_d: float = _u2mm(2 * 1358.627)  # from ellipse rx
	hole_oversize: float = 0.0

	# Labels (separate solid)
	label_height: float = 0.2
	label_font: str = "Arial"
	label_font_style: FontStyle = FontStyle.BOLD
	label_size: float = 3.2
	labels_y_offset: float = 0.0

	# Place labels under holes with this offset from the hole center (dx, dy)
	label_offset: tuple[float, float] = (0.0, -7.0)

	# Branding text (top and bottom)
	brand_text_top: str = "Eight4aWish"
	brand_text_bottom: str = "Secret"
	brand_size: float = 4.0
	brand_height: float = 0.2
	brand_margin: float = 4.0

	# Labels placed below each hole (top-to-bottom, left-to-right ordering).
	# 18 entries for the 3×6 grid.  Use "" to skip a label.
	hole_labels_below: tuple[str, ...] = (
		# Row 1 (top):  col1   col2   col3
		"",            "",   "MENU",
		# Row 2:
		"",            "",   "X",
		# Row 3:
		"CHAOS",            "TUNE",   "Y",
		# Row 4:
		"TAME",           "CHAOS",  "OUT-L",
		# Row 5:
		"V/OCT",           "CHAR",  "OUT-R",
		# Row 6 (bottom):
		"GATE",           "TAME",  "AUD-IN",
	)
	# Labels placed above each hole ("" for none)
	hole_labels_above: tuple[str, ...] = (
		"", "", "",
		"", "", "",
		"", "", "",
		"", "", "",
		"", "", "",
		"", "", "",
	)

	# Remove/disable holes (sorted top-to-bottom, left-to-right) to make room for the OLED.
	# 0,1 = row1 col1/col2 (blank holes); 3,4 = row2 col1/col2 (GATE, ROOT)
	remove_hole_indices: tuple[int, ...] = (0, 1, 3, 4)

	# Which two holes define the OLED placement area (by sorted index).
	# Anchored at top-left (0) and row2-col2 (4) to centre the screen in the 2×2 cleared area.
	screen_anchor_indices: tuple[int, int] = (0, 4)

	# Screen (OLED)
	screen_enable: bool = True
	screen_w: float = 24.0
	screen_h: float = 12.5
	# Hole diameter for OLED mounting
	screen_mount_hole_d: float = 3.0
	# Centre-to-centre spacing of the 4 mount holes (square pattern)
	screen_mount_spacing: float = 23.5
	# Distance from top edge of screen cutout to centre of top mount holes
	screen_top_gap: float = 3.2
	# Index into holes_sorted() whose Y the bottom mount holes should align with
	screen_bottom_hole_align_index: int = 5

	# Render hints: column-2 controls are trimmers; MENU (idx 2) is a button.
	trimmer_hole_indices: tuple[int, ...] = (7, 10, 13, 16)
	button_hole_indices: tuple[int, ...] = (2,)
	# Befaco nut colour overrides by label: X/Y are CV outputs (gold); V/OCT,
	# GATE and AUD-IN are silver.
	nut_overrides: tuple[tuple[str, str], ...] = (
		("X", "nut_gold"),
		("Y", "nut_gold"),
		("V/OCT", "nut_silver"),
		("GATE", "nut_silver"),
		("AUD-IN", "nut_silver"),
	)

	# Real-life finish: dark grey panel with white lettering.
	base_color: tuple[float, float, float] = (0.028, 0.028, 0.032)
	label_color: tuple[float, float, float] = (0.92, 0.92, 0.93)

	def _content_offsets(self) -> tuple[float, float]:
		"""Center SVG-derived geometry onto the standard panel size."""
		dx = (self.panel_w - SVG_PANEL_W_MM) / 2
		dy = (self.panel_h - SVG_PANEL_H_MM) / 2
		return (dx, dy)

	def _maybe_flip(self, x: float, y: float) -> tuple[float, float]:
		if self.flip_y:
			return (x, self.panel_h - y)
		return (x, y)

	def holes_xy(self) -> list[tuple[float, float]]:
		dx, dy = self._content_offsets()
		holes: list[tuple[float, float]] = []
		for cx_u in HOLE_CX_U:
			for cy_u in HOLE_CY_U:
				x0, y0 = _svg_to_panel_xy(cx_u, cy_u)
				x, y = (x0 + dx, y0 + dy + self.labels_y_offset)
				x, y = self._maybe_flip(x, y)
				# Shift content up after the flip so it always moves the holes
				# toward the top edge regardless of flip_y.
				holes.append((x, y + self.content_y_offset))
		return holes

	def holes_sorted(self) -> list[tuple[float, float]]:
		holes = self.holes_xy()
		holes.sort(key=lambda pt: (-pt[1], pt[0]))  # top-to-bottom, left-to-right
		return holes

	def holes_enabled_sorted(self) -> list[tuple[float, float]]:
		holes = self.holes_sorted()
		disabled = set(int(i) for i in self.remove_hole_indices)
		return [pt for idx, pt in enumerate(holes) if idx not in disabled]

	def eurorack_mount_slot_centers(self) -> list[tuple[float, float]]:
		"""Return 4 slot centers derived from top-left at (x=4, y=11 from top)."""
		xL = float(self.mount_x_from_left)
		xR = float(self.panel_w - self.mount_x_from_left)
		yT = float(self.panel_h - self.mount_y_from_top)
		yB = float(self.mount_y_from_top)
		return [(xL, yT), (xR, yT), (xL, yB), (xR, yB)]

	def screen_geometry(self) -> tuple[tuple[float, float], list[tuple[float, float]]]:
		"""Return (screen_center_xy, mount_hole_centers).

		Horizontal: screen centred on the X midpoint of the two anchor holes.
		Vertical: bottom mount holes aligned to the Y of screen_bottom_hole_align_index;
		screen position and top mount holes are derived from that anchor + screen_top_gap.
		"""

		holes = self.holes_sorted()

		a0, a1 = self.screen_anchor_indices
		screen_cx = (holes[int(a0)][0] + holes[int(a1)][0]) / 2

		# Derive screen_cy from the bottom mount hole alignment:
		#   bottom_holes_y  = holes[align_index].y
		#   mount_cy        = bottom_holes_y + half
		#   mount_cy        = screen_cy + screen_h/2 + screen_top_gap - half
		#   => screen_cy    = bottom_holes_y + screen_mount_spacing - screen_h/2 - screen_top_gap
		half = self.screen_mount_spacing / 2
		bottom_holes_y = holes[self.screen_bottom_hole_align_index][1]
		screen_cy = bottom_holes_y + self.screen_mount_spacing - self.screen_h / 2 - self.screen_top_gap

		mount_cy = screen_cy + self.screen_h / 2 + self.screen_top_gap - half
		mount_pts = [
			(screen_cx - half, mount_cy - half),
			(screen_cx + half, mount_cy - half),
			(screen_cx - half, mount_cy + half),
			(screen_cx + half, mount_cy + half),
		]

		return (screen_cx, screen_cy), mount_pts

	def mount_slots_mm(self) -> tuple[list[tuple[float, float]], float, float]:
		dx, dy = self._content_offsets()
		centers, slot_len, slot_w = _slot_centers_and_size_mm()
		centers2 = [self._maybe_flip(c[0] + dx, c[1] + dy) for c in centers]
		return (centers2, slot_len, slot_w)

	def brand_bottom_pos(self) -> tuple[float, float]:
		return self._maybe_flip(self.panel_w / 2, self.brand_margin)

	def brand_top_pos(self) -> tuple[float, float]:
		return self._maybe_flip(self.panel_w / 2, self.panel_h - self.brand_margin)


def build_base(params: FaceplateParams) -> object:
	"""Return the base panel solid with cutouts subtracted."""

	cut_z0 = -0.2
	cut_h = params.thickness + 0.4

	holes = params.holes_enabled_sorted()

	with BuildPart() as p:
		Box(
			params.panel_w,
			params.panel_h,
			params.thickness,
			align=(Align.MIN, Align.MIN, Align.MIN),
			mode=Mode.ADD,
		)

		with BuildSketch(Plane.XY.offset(cut_z0)):
			# Eurorack mounting slots
			if params.add_mount_slots:
				with Locations(*params.eurorack_mount_slot_centers()):
					SlotOverall(params.mount_slot_overall_len, params.mount_hole_d)

			with Locations(*holes):
				Circle((params.hole_d + params.hole_oversize) / 2)

			# OLED cutout + mount holes
			if params.screen_enable:
				(sx, sy), mount_pts = params.screen_geometry()
				with Locations((sx, sy)):
					Rectangle(params.screen_w, params.screen_h, align=(Align.CENTER, Align.CENTER))
				with Locations(*mount_pts):
					Circle(params.screen_mount_hole_d / 2)

		extrude(amount=cut_h, mode=Mode.SUBTRACT)

	return p.part


def build_labels(params: FaceplateParams) -> object | None:
	"""Return a separate solid containing raised labels/branding."""

	if params.label_height <= 0 and params.brand_height <= 0:
		return None

	height = max(params.label_height, params.brand_height)
	if height <= 0:
		return None

	with BuildPart() as p:
		def add_text_extrusion(txt: str, *, x: float, y: float, rot: float, font_size: float) -> None:
			dx, dy = _text_local_offset(txt, font=params.label_font, style=params.label_font_style, font_size=font_size)
			with BuildSketch(Plane.XY.offset(params.thickness)) as sk:
				with Locations(Location((x, y, 0), (0, 0, rot))):
					with Locations((dx, dy)):
						Text(txt, font_size=font_size, font=params.label_font, font_style=params.label_font_style)
			extrude(to_extrude=sk.sketch, amount=height, mode=Mode.ADD)

		# Branding
		if params.brand_text_top.strip():
			bx, by = params.brand_top_pos()
			add_text_extrusion(params.brand_text_top, x=bx, y=by, rot=0.0, font_size=params.brand_size)
		if params.brand_text_bottom.strip():
			bx, by = params.brand_bottom_pos()
			add_text_extrusion(params.brand_text_bottom, x=bx, y=by, rot=0.0, font_size=params.brand_size)

		# Hole labels
		holes_all = params.holes_sorted()
		dx_off, dy_off = params.label_offset

		disabled = set(int(i) for i in params.remove_hole_indices)
		for idx, (hx, hy) in enumerate(holes_all):
			if idx in disabled:
				continue
			if idx < len(params.hole_labels_below):
				txt = params.hole_labels_below[idx].strip()
				if txt:
					add_text_extrusion(txt, x=hx + dx_off, y=hy + dy_off, rot=0.0, font_size=params.label_size)
			if idx < len(params.hole_labels_above):
				txt = params.hole_labels_above[idx].strip()
				if txt:
					add_text_extrusion(txt, x=hx + dx_off, y=hy - dy_off, rot=0.0, font_size=params.label_size)

	return p.part


def build_faceplate(params: FaceplateParams, export_mode: ExportMode = "combined") -> tuple[object | None, object | None]:
	base = build_base(params) if export_mode in ("combined", "base") else None
	labels = build_labels(params) if export_mode in ("combined", "labels") else None
	return base, labels


def export_print_template(params: FaceplateParams, svg: Path | None = None, dxf: Path | None = None) -> None:
	"""Export a 1:1 outline/cutouts template for paper printing."""

	from build123d import Rectangle

	holes = params.holes_enabled_sorted()

	with BuildSketch(Plane.XY) as outline:
		Rectangle(params.panel_w, params.panel_h, align=(Align.MIN, Align.MIN))

	with BuildSketch(Plane.XY) as cutouts:
		if params.add_mount_slots:
			with Locations(*params.eurorack_mount_slot_centers()):
				SlotOverall(params.mount_slot_overall_len, params.mount_hole_d)
		with Locations(*holes):
			Circle(params.hole_d / 2)

		if params.screen_enable:
			(sx, sy), mount_pts = params.screen_geometry()
			with Locations((sx, sy)):
				Rectangle(params.screen_w, params.screen_h, align=(Align.CENTER, Align.CENTER))
			with Locations(*mount_pts):
				Circle(params.screen_mount_hole_d / 2)

	if svg is not None:
		exp = ExportSVG(margin=5, line_weight=0.18)
		exp.add_layer("outline")
		exp.add_layer("cutouts")
		exp.add_shape(outline.sketch, layer="outline")
		exp.add_shape(cutouts.sketch, layer="cutouts")
		exp.write(svg)

	if dxf is not None:
		exp = ExportDXF()
		exp.add_layer("outline")
		exp.add_layer("cutouts")
		exp.add_shape(outline.sketch, layer="outline")
		exp.add_shape(cutouts.sketch, layer="cutouts")
		exp.write(dxf)


def main() -> None:
	import argparse

	parser = argparse.ArgumentParser(description="Build N8Synth 10HP 3x6 Eurorack panel from SVG-derived geometry")
	parser.add_argument("--export-mode", choices=("combined", "base", "labels"), default="combined")
	parser.add_argument("--stl", type=Path, default=None, help="Export STL to this path")
	parser.add_argument("--stl-base", type=Path, default=None, help="Export base STL to this path")
	parser.add_argument("--stl-labels", type=Path, default=None, help="Export labels STL to this path")
	parser.add_argument("--step", type=Path, default=None, help="Export STEP to this path")
	parser.add_argument("--template-svg", type=Path, default=None, help="Export a 1:1 SVG print template")
	parser.add_argument("--template-dxf", type=Path, default=None, help="Export a 1:1 DXF print template")
	args = parser.parse_args()

	params = FaceplateParams()

	if args.template_svg is not None or args.template_dxf is not None:
		export_print_template(params, svg=args.template_svg, dxf=args.template_dxf)

	base, labels = build_faceplate(params, export_mode=args.export_mode)

	if args.stl is not None:
		if args.export_mode == "combined":
			from build123d import Compound

			export_stl(Compound([o for o in (base, labels) if o is not None]), args.stl)
		elif args.export_mode == "base" and base is not None:
			export_stl(base, args.stl)
		elif args.export_mode == "labels" and labels is not None:
			export_stl(labels, args.stl)

	if args.stl_base is not None and base is not None:
		export_stl(base, args.stl_base)
	if args.stl_labels is not None and labels is not None:
		export_stl(labels, args.stl_labels)

	if args.step is not None:
		if args.export_mode == "combined":
			from build123d import Compound

			export_step(Compound([o for o in (base, labels) if o is not None]), args.step)
		elif args.export_mode == "base" and base is not None:
			export_step(base, args.step)
		elif args.export_mode == "labels" and labels is not None:
			export_step(labels, args.step)

	try:
		if args.export_mode == "combined":
			show(
				base,
				labels,
				names=["base", "labels"],
				colors=[params.base_color, params.label_color],
				reset_camera=Camera.RESET,
				grid=True,
				port=_ocp_port(),
			)
		elif args.export_mode == "base" and base is not None:
			show(
				base,
				names=["base"],
				colors=[params.base_color],
				reset_camera=Camera.RESET,
				grid=True,
				port=_ocp_port(),
			)
		elif args.export_mode == "labels" and labels is not None:
			show(
				labels,
				names=["labels"],
				colors=[params.label_color],
				reset_camera=Camera.RESET,
				grid=True,
				port=_ocp_port(),
			)
	except RuntimeError as ex:
		print("\nOCP viewer is not reachable.")
		print("- If you're using the VS Code extension: open 'OCP CAD Viewer' and ensure the backend is running.")
		print("- Or start the standalone viewer with: ./.venv/bin/python -m ocp_vscode --port 3939")
		print(f"\nDetails: {ex}")


if __name__ == "__main__":
	main()