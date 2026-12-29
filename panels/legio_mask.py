"""Face masks for Noise Engineering's Legio, one per firmware: Secret, Joy, and Noise Engineering's own Snare Legio.

David's idea (2026-12-21): a thin sheet over the module's own panel, as Boy's masks (teensy_move_reva_mask.py),
held by the four rack screws. Take the screws out, slip it over the knobs, put them back: no knob or nut comes off,
and the Legio's panel stays the structure. Noise Engineering's own overlays aren't held by the screws: they are cut
away round them and grip the hardware.

Every hole centre is Noise Engineering's, from `panel.svg` in the "Printable Panels" zip on their Legio page (read
2026-12-21). That file's hole sizes are the panel's, too small to pass the nuts, so the openings here are scaled off
their photograph of a fitted overlay and still to be checked on the module with the 1:1 paper template. The side
jacks and the switches sit too near the edge for a closed hole, so theirs run out through it, as on NE's overlays.

Lettering: as Boy's masks, Arial Bold, 3.2 mm type for the labels (capitals 2.3 mm tall) and 4.0 mm for the name; NE's
capitals are 1.6 mm. A label too wide for its gap on a 6HP panel is set in Arial Narrow Bold at the same size
(`narrow`), so no name is shortened: CHAOS and DECAY between the audio jacks, and a switch's upper name beside the
lower knob (David, 2026-12-29: like for like with Boy, not larger). Each name sits under its control. A switch's
upper name is its up position and its lower name its down position; the middle is normal play.
A switch with one name, as on Noise Engineering's own firmwares, has it below, where their panels put it.

Snare is Noise Engineering's Snare Legio, for David's own module (2026-12-29). Its names are theirs, from their panel
(noiseengineering.us/panels/snare_legio.webp) and manual, in our capitals: the encoder Pitch/Mute, Decay and Noise on
the knobs and their CV jacks, the switches Impact and Wire, the jacks Hit (the gate), Pitch, Mix L/R in and Out L/R.
It carries no Eight4aWish lines: the firmware is theirs.

Run:  ./.venv/bin/python panels/legio_mask.py
Writes exports/panels/legio_<app>_mask_base.stl and _labels.stl, a 1:1 paper template (.pdf, print at 100 %) and
render/out/legio_masks/legio_<app>_mask.png. It stops if a label comes too near an opening, the edge, a rack screw's
head or another label, or if the sheet gets too thin between two openings.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from build123d import (Align, BuildSketch, Circle, Compound, FontStyle, Location, Locations, Mode, Plane, Rectangle,
                       SlotOverall, Text, export_stl, extrude)

ROOT = Path(__file__).resolve().parent.parent
W, H = 30.0, 128.5

# hole centres, mm from the left and TOP edges
RACK = [(7.740, 3.001), (22.980, 3.001), (7.740, 125.501), (22.980, 125.501)]
LEDS = [(4.050, 14.402), (26.910, 14.402)]
KNOBS = {"encoder": (15.480, 19.165), "knob1": (15.480, 37.262), "knob2": (15.480, 57.583)}
SWITCHES = {"left": (4.050, 65.202), "right": (26.910, 65.202)}
JACKS = {"gate": (15.480, 75.870), "enc": (5.161, 82.982), "cv2": (24.846, 82.982), "cv1": (15.480, 90.348),
         "in_l": (5.161, 98.222), "out_l": (24.846, 98.222), "in_r": (5.161, 112.192), "out_r": (24.846, 112.192)}


@dataclass(frozen=True)
class Mask:
	app: str
	under: dict[str, str]                 # name under a knob or a jack; leave out what the app doesn't use
	switch: dict[str, tuple[str, str] | str]   # (up, down), or one name below the switch
	brand: tuple[str, ...] = ("Eight", "4a", "Wish")
	leds: tuple[str, str] = ("#404048", "#404048")   # the preview's LEDs, left and right, as the firmware plays
	narrow: tuple[str, ...] = ()          # labels in Arial Narrow Bold: a key of `under`, or "<switch>_up"/"_down"
	nudge: dict[str, tuple[float, float]] | None = None   # a label moved (right, down) by mm, keyed as `narrow`
	thickness: float = 1.0
	label_height: float = 0.2
	knob_d: float = 12.8                  # NE's photograph: 12.8
	jack_d: float = 9.7                   # 9.7
	switch_d: float = 8.8                 # 8.7
	led_d: float = 3.5
	head_d: float = 11.0                  # David's knurled rack screws
	font: str = "Arial"
	narrow_font: str = "Arial Narrow"
	size: float = 3.2
	name_size: float = 4.0
	gap: float = 0.7                      # a knob's or switch's opening to its name
	jack_gap: float = 0.4                 # a jack's: the lowest names clear the knurled screws by 0.2
	min_gap: float = 0.35                 # CHAOS between the audio jacks sets it
	min_web: float = 1.5


MASKS = {
	"secret": Mask(
		app="Secret",
		under={"encoder": "CHAR", "knob1": "CHAOS", "knob2": "TAME", "gate": "GATE", "enc": "V/OCT", "cv1": "CHAOS",
		       "cv2": "TAME", "out_l": "OUT L", "out_r": "OUT R"},
		switch={"left": ("PITCH", "WILD"), "right": ("TUNE", "ENV")},
		leds=("#f2f2f4", "#FF6000"),   # the pitched bank, white; its first model, orange
		narrow=("cv1", "left_up", "right_up"),
	),
	"joy": Mask(
		app="Joy",
		under={"encoder": "FM AMT", "knob1": "TIMBRE", "knob2": "COLOR", "gate": "GATE", "enc": "V/OCT",
		       "cv1": "TMBR", "cv2": "COLR", "in_l": "FM", "out_l": "OUT L", "out_r": "OUT R"},
		# The jacks' names shortened, as Joy's patch.Init panel does (daisy_braids.py: TMBR): TIMBRE runs into
		# the audio jacks either side of CV 1's name, and COLOR into CV 1's opening.
		switch={"left": ("1-4", "5-8"), "right": ("TUNE", "ENV")},
		leds=("#f2f2f4", "#FF6000"),   # ANALOG, white; CSAW, orange
		narrow=("right_up",),
		nudge={"cv2": (0.3, 0.0)},     # COLR out towards the edge, clear of CV 1's opening
	),
	"snare": Mask(
		app="Snare",
		under={"encoder": "PITCH/MUTE", "knob1": "DECAY", "knob2": "NOISE", "gate": "HIT", "enc": "PITCH",
		       "cv1": "DECAY", "cv2": "NOISE", "in_l": "MIX L", "out_l": "OUT L", "in_r": "MIX R", "out_r": "OUT R"},
		switch={"left": "IMPACT", "right": "WIRE"},
		brand=(),
		leds=("#00FF40", "#f2f2f4"),   # Snare Legio's boot colours, green and white
		narrow=("cv1", "cv2"),
		nudge={"left_down": (0.0, -0.1)},   # IMPACT up, clear of the gate jack
	),
}


def _opening(x: float, y: float, d: float, notch: bool):
	"""A round opening, or one that runs out through the nearer side edge."""
	with BuildSketch() as sk:
		with Locations((x, H - y)):
			Circle(d / 2)
		if notch:
			left = x < W / 2
			w = (x if left else W - x) + 1
			with Locations((x, H - y)):
				Rectangle(w, d, align=(Align.MAX if left else Align.MIN, Align.CENTER))
	return sk.sketch


def openings(m: Mask) -> dict[str, object]:
	out = {k: _opening(*p, m.knob_d, False) for k, p in KNOBS.items()}
	out |= {f"led{i}": _opening(*p, m.led_d, False) for i, p in enumerate(LEDS)}
	out |= {f"switch_{k}": _opening(*p, m.switch_d, True) for k, p in SWITCHES.items()}
	out |= {k: _opening(*p, m.jack_d, k not in ("gate", "cv1")) for k, p in JACKS.items()}
	return out


def _text(txt: str, x: float, y: float, size: float, font: str):
	"""Text centred on its own outline at (x, y), y from the top."""
	with BuildSketch() as sk:
		Text(txt, font_size=size, font=font, font_style=FontStyle.BOLD)
	b = sk.sketch.bounding_box()
	return sk.sketch.moved(Location((x - (b.min.X + b.max.X) / 2, H - y - (b.min.Y + b.max.Y) / 2, 0)))


def labels(m: Mask) -> list[tuple[str, object]]:
	cap = _text("H", 0, 0, m.size, m.font).bounding_box().size.Y
	keep = m.min_gap + 0.05

	def put(key, txt, x, y):
		nx, ny = (m.nudge or {}).get(key, (0.0, 0.0))
		t = _text(txt, x + nx, y + ny, m.size, m.narrow_font if key in m.narrow else m.font)
		b = t.bounding_box()   # nudged in from the edge if it would run too near it
		dx = max(keep - b.min.X, 0) - max(b.max.X - (W - keep), 0)
		return (txt, t.moved(Location((dx, 0, 0))))

	out = []
	for k, txt in m.under.items():
		x, y = KNOBS.get(k) or JACKS[k]
		r = m.knob_d / 2 + m.gap if k in KNOBS else m.jack_d / 2 + m.jack_gap
		if k in ("gate", "cv1"):
			x = 15.0                      # midway between the side jacks either side of its name
		out.append(put(k, txt, x, y + r + cap / 2))
	for k, names in m.switch.items():
		x, y = SWITCHES[k]
		up, down = (None, names) if isinstance(names, str) else names
		if up:
			out.append(put(f"{k}_up", up, x, y - m.switch_d / 2 - m.gap - cap / 2))
		out.append(put(f"{k}_down", down, x, y + m.switch_d / 2 + m.gap + cap / 2))
	out.append((m.app, _text(m.app, W / 2, 10.35, m.name_size, "Arial")))
	for i, line in enumerate(m.brand):    # between the audio jacks, clear of the knurled screws
		out.append((line, _text(line, 15.0, 103.2 + 4.0 * i, m.size, "Arial")))
	return out


def sheet(m: Mask):
	with BuildSketch() as sk:
		Rectangle(W, H, align=(Align.MIN, Align.MIN))
		with Locations(*[(x, H - y) for x, y in RACK]):
			SlotOverall(4.0, 3.2, mode=Mode.SUBTRACT)
	s = sk.sketch
	for o in openings(m).values():
		s = s - o
	return s


def check(m: Mask) -> list[str]:
	bad = []
	ops, labs = openings(m), labels(m)
	heads = {f"rack screw {i}": _opening(x, y, m.head_d, False) for i, (x, y) in enumerate(RACK)}
	for (a, sa), (b, sb) in combinations(ops.items(), 2):
		if (d := sa.distance_to(sb)) < m.min_web:
			bad.append(f"{d:.2f} mm of sheet between {a} and {b}")
	for t, s in labs:
		b = s.bounding_box()
		if min(b.min.X, b.min.Y, W - b.max.X, H - b.max.Y) < m.min_gap:
			bad.append(f"{t} is too near the edge")
		for k, o in (ops | heads).items():
			lim = 0.05 if k in heads else m.min_gap
			if (d := s.distance_to(o)) < lim:
				bad.append(f"{t} is {d:.2f} mm from {k}")
	for (a, sa), (b, sb) in combinations(labs, 2):
		if (d := sa.distance_to(sb)) < m.min_gap:
			bad.append(f"{a} is {d:.2f} mm from {b}")
	n = len(sheet(m).faces())
	if n != 1:
		bad.append(f"the sheet is in {n} pieces")
	return bad


def _path(sketch):
	import numpy as np
	from matplotlib.path import Path as MPath
	v, c = [], []
	for f in sketch.faces():
		for w in [f.outer_wire(), *f.inner_wires()]:
			p = [e.position_at(t) for e in w.order_edges()
			     for t in np.linspace(0, 1, 2 if e.geom_type.name == "LINE" else 90)[:-1]]
			v += [(q.X, q.Y) for q in p] + [(p[0].X, p[0].Y)]
			c += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
	return MPath(v, c)


def pictures(m: Mask, template: Path, preview: Path) -> None:
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.patches import Circle as Disc, PathPatch, Rectangle as Box, RegularPolygon

	base, labs = _path(sheet(m)), [_path(s) for _, s in labels(m)]
	fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
	ax = fig.add_axes(((210 - W) / 2 / 210, (297 - H) / 2 / 297, W / 210, H / 297))
	ax.add_patch(PathPatch(base, facecolor="none", edgecolor="black", lw=0.3))
	for p in labs:
		ax.add_patch(PathPatch(p, facecolor="black", edgecolor="none"))
	ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
	fig.text(0.5, 0.2, f"{m.app} for Legio. Print at 100 %: the outline is 30 x 128.5 mm. Cut the holes out and lay it over.",
	         ha="center", fontsize=8)
	fig.savefig(template); plt.close(fig)

	pad = 6
	fig = plt.figure(figsize=((2 * W + 3 * pad) / 25.4 * 2, (H + 2 * pad) / 25.4 * 2), facecolor="#8a8a90")
	ax = fig.add_axes((0, 0, 1, 1))
	from matplotlib.transforms import Affine2D
	for n, fitted in enumerate((False, True)):
		ox = n * (W + pad)
		if fitted:
			ax.add_patch(Box((ox, 0), W, H, facecolor="#b9babd"))
		tr = Affine2D().translate(ox, 0)
		for p, col in [(base, "#141416"), *[(q, "#f2f2f4") for q in labs]]:
			ax.add_patch(PathPatch(p.transformed(tr), facecolor=col, edgecolor="none"))
		if not fitted:
			continue
		def hexnut(x, y, r): ax.add_patch(RegularPolygon((ox + x, H - y), 6, radius=r, facecolor="#8d8d92", edgecolor="#6a6a6e", lw=0.6))
		def disc(x, y, r, col): ax.add_patch(Disc((ox + x, H - y), r, facecolor=col))
		for x, y in JACKS.values(): hexnut(x, y, 4.5); disc(x, y, 3.0, "#c9c9cc"); disc(x, y, 1.8, "#050506")
		for x, y in SWITCHES.values(): hexnut(x, y, 3.6); disc(x, y, 2.2, "#c9c9cc"); disc(x, y, 1.1, "#f0f0f0")
		for k, (x, y) in KNOBS.items():
			hexnut(x, y, 5.9); disc(x, y, 5.1, "#26262a")
			if k != "encoder": ax.plot([ox + x, ox + x], [H - y + 1.2, H - y + 4.6], color="#f2f2f4", lw=2.4)
		for (x, y), col in zip(LEDS, m.leds): disc(x, y, 1.5, col)
		for x, y in RACK: disc(x, y, m.head_d / 2, "#3a3a3f"); disc(x, y, m.head_d / 2 - 1.2, "#55555b")
	ax.set(xlim=(-pad, 2 * W + 2 * pad), ylim=(-pad, H + pad)); ax.axis("off")
	fig.savefig(preview, dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)


def main() -> None:
	out, prev = ROOT / "exports" / "panels", ROOT / "render" / "out" / "legio_masks"
	prev.mkdir(parents=True, exist_ok=True)
	for key, m in MASKS.items():
		if bad := check(m):
			sys.exit(f"{m.app}, not written:\n  " + "\n  ".join(bad))
		stem = f"legio_{key}_mask"
		base = extrude(sheet(m), amount=m.thickness)
		export_stl(base, out / f"{stem}_base.stl")
		export_stl(Compound([extrude(Plane.XY.offset(m.thickness) * s, amount=m.label_height) for _, s in labels(m)]),
		           out / f"{stem}_labels.stl")
		pictures(m, out / f"{stem}_template.pdf", prev / f"{stem}.png")
		print(f"{m.app}: all checks passed; {stem} written")


if __name__ == "__main__":
	main()
