"""MOCK-UP: a face mask for Health's panel (analogue board Rev B, ESP32-P4), for a Retrospective app.

For David to judge the layout (2026-12-20); no firmware exists, and nothing has been printed. The same idea as Boy's
masks (teensy_move_reva_mask.py): a thin sheet the full size of the panel, on the panel's own rack screws, that hides
every label and puts the app's name where the panel says Health.

Every position is read from Health's LAYOUT (p4_gesture.py), so the mask can't drift from the panel. What each control
and jack would do, and the board channel behind it as built (eurorack_electronics docs/analogue_board_revb.md, section 8):

    MENU encoder                    SAVE  button: keep the last few minutes   LINK  button: Ableton Link on or off
    LEVEL pot: record level         LENGTH pot: how far back SAVE reaches      MON   pot: monitor and playback level
    CLK, RST, RUN                   clock, reset and run OUT, from Link: two-way CV channels set as outputs
    IN 3, IN 4, IN 5                extra tracks IN: two-way CV channels set as inputs (15 kHz, so basses, kicks and CV)
    IN-L, IN-R                      the stereo pair, through the codec; IN-L feeds IN-R when IN-R is empty
    SAVE (jack)                     a gate does what the button does (the panel's RST, a gate input)
    CLK-IN                          tempo from the rack when there's no Link (the panel's CLK, a gate input)
    OUT-L, OUT-R                    monitor, or playback of a take

Clearances to confirm on the module before any print: the pots' knobs and the buttons' nuts. The encoder and jack
figures are Boy's (a 10 mm knob, Befaco Bananuts).

Run:
  ./.venv/bin/python panels/p4_gesture_mask.py      # writes render/out/health_masks/retrospective_mask.png
It checks every label clears every hole, the rack slots, the panel edge and its neighbours, and that the panel's own
labels stay hidden; it stops if one doesn't.
"""

from __future__ import annotations

import sys
from pathlib import Path

from build123d import Align, BuildSketch, Circle, Locations, Mode, Rectangle, SlotOverall

from p4_gesture import LAYOUT
from teensy_move_reva_mask import PANEL, _circle_to_box, _paths, _text_sketch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "render" / "out" / "health_masks" / "retrospective_mask.png"

APP = "Retrospective"
APP_SIZE = 4.0
# the panel's label -> the mask's
LABELS = {
	"MENU": "MENU", "BTN1": "SAVE", "BTN2": "LINK",
	"X": "LEVEL", "Y": "LENGTH", "Z": "MON",
	"X1": "CLK", "Y1": "RST", "Z1": "RUN",
	"X2": "IN 3", "Y2": "IN 4", "Z2": "IN 5",
	"IN-L": "IN-L", "RST": "SAVE", "OUT-L": "OUT-L",
	"IN-R": "IN-R", "CLK": "CLK-IN", "OUT-R": "OUT-R",
}
CLEAR_D = {"encoder": 11.0, "pot": 11.0, "button": 10.5, "jack": 10.5}
MIN_GAP, MIN_WEB, MIN_COVER = 0.6, 1.0, 0.4  # as Boy's masks

W, H = LAYOUT["panel_w"], LAYOUT["panel_h"]
CONTROLS = LAYOUT["controls"]
SLOTS = LAYOUT["mounts"]
SLOT_L, SLOT_D = PANEL.mount_slot_overall_len, PANEL.mount_hole_d


def mask_sketch():
	with BuildSketch() as sk:
		Rectangle(W, H, align=(Align.MIN, Align.MIN))
		with Locations(*SLOTS):
			SlotOverall(SLOT_L, SLOT_D, mode=Mode.SUBTRACT)
		for c in CONTROLS:
			with Locations((c["x"], c["y"])):
				Circle(CLEAR_D[c["kind"]] / 2, mode=Mode.SUBTRACT)
	return sk.sketch


def mask_texts():
	out = []
	for c in CONTROLS:
		# below each hole: 2.15 mm from its edge to the letters' middle, which is where Boy's jack labels sit
		out.append((LABELS[c["label"]], c["x"], c["y"] - CLEAR_D[c["kind"]] / 2 - 2.15, c["label_size"]))
	out.append((APP, *PANEL.brand_bottom_pos(), APP_SIZE))
	out.append(("Eight4aWish", *PANEL.brand_top_pos(), PANEL.brand_size))
	return out


def panel_texts():
	out = [(c["label"], c["x"], c["y"] + c["label_dy"], c["label_size"]) for c in CONTROLS]
	out.append((LAYOUT["brand_top"], *PANEL.brand_bottom_pos(), PANEL.brand_size))
	out.append((LAYOUT["brand_bottom"], *PANEL.brand_top_pos(), PANEL.brand_size))
	return out


def sketches(texts):
	return [(t, _text_sketch(t, x, y, s)) for t, x, y, s in texts]


def box(sk):
	b = sk.bounding_box()
	return (b.min.X, b.min.Y, b.max.X, b.max.Y)


def box_gap(a, b):
	gx, gy = max(b[0] - a[2], a[0] - b[2], 0), max(b[1] - a[3], a[1] - b[3], 0)
	return (gx * gx + gy * gy) ** 0.5 if gx or gy else -1.0


def check(mask_labels, panel_labels) -> list[str]:
	slots = [(x - SLOT_L / 2, y - SLOT_D / 2, x + SLOT_L / 2, y + SLOT_D / 2) for x, y in SLOTS]
	discs = [(c["label"], c["x"], c["y"], CLEAR_D[c["kind"]] / 2) for c in CONTROLS]
	bad = []

	def nearest(b):
		return min([_circle_to_box(x, y, r, b) for _, x, y, r in discs] + [box_gap(b, s) for s in slots])

	for i, (n, x, y, r) in enumerate(discs):
		webs = [min(x, y, W - x, H - y) - r] + [_circle_to_box(x, y, r, s) for s in slots]
		webs += [((x - x2) ** 2 + (y - y2) ** 2) ** 0.5 - r - r2 for _, x2, y2, r2 in discs[i + 1:]]
		if min(webs) < MIN_WEB:
			bad.append(f"the hole over the panel's {n} leaves only {min(webs):.2f} mm of mask")
	boxes = [(t, box(sk)) for t, sk in mask_labels]
	for i, (t, b) in enumerate(boxes):
		edge = min(b[0], b[1], W - b[2], H - b[3])
		if min(edge, nearest(b)) < MIN_GAP:
			bad.append(f"{t}: {edge:.2f} mm to the edge, {nearest(b):.2f} mm to an opening")
		bad += [f"{t} and {t2} touch" for t2, b2 in boxes[i + 1:] if box_gap(b, b2) < MIN_GAP]
	for t, sk in panel_labels:
		if nearest(box(sk)) < MIN_COVER:
			bad.append(f"the panel's own {t} would show ({nearest(box(sk)):.2f} mm from an opening)")
	return bad


def picture(mask_labels, panel_labels) -> None:
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from matplotlib.patches import Circle as Disc, PathPatch, Rectangle as Box2D
	from matplotlib.transforms import Affine2D

	gap, cap = 14.0, 11.0
	total_w, total_h = 2 * W + 3 * gap, H + cap + 6
	fig = plt.figure(figsize=(total_w / 25.4 * 2.2, total_h / 25.4 * 2.2), facecolor="#8a8a90")
	ax = fig.add_axes((0, 0, 1, 1))
	sheet = mask_sketch()
	for x0, masked in ((gap, False), (2 * gap + W, True)):
		shift = Affine2D().translate(x0, 0)
		ax.add_patch(Box2D((x0, 0), W, H, facecolor="#26262a"))
		for x, y in SLOTS:
			ax.add_patch(Box2D((x0 + x - SLOT_L / 2, y - SLOT_D / 2), SLOT_L, SLOT_D, facecolor="#8a8a90"))
		if masked:
			for p in _paths(sheet):
				ax.add_patch(PathPatch(p.transformed(shift), facecolor="#111113", edgecolor="none"))
		for c in CONTROLS:
			x, y, k = x0 + c["x"], c["y"], c["kind"]
			if k == "jack":
				ax.add_patch(Disc((x, y), 3.9, facecolor="#8d8d92"))
				ax.add_patch(Disc((x, y), 1.8, facecolor="#050506"))
			elif k == "button":
				ax.add_patch(Disc((x, y), 3.9, facecolor="#8d8d92"))
				ax.add_patch(Disc((x, y), 2.3, facecolor="#c33"))
			else:
				ax.add_patch(Disc((x, y), 5.0, facecolor="#b9b9bd"))
				if k == "pot":
					ax.add_patch(Box2D((x - 0.35, y + 1.2), 0.7, 3.6, facecolor="#1a1a1c"))
		for _, sk in (mask_labels if masked else panel_labels):
			for p in _paths(sk):
				ax.add_patch(PathPatch(p.transformed(shift), facecolor="#ececee", edgecolor="none"))
		ax.text(x0 + W / 2, H + cap / 2, "With the mock-up mask" if masked else "Health's panel now",
		        ha="center", va="center", fontsize=15, color="#111113")
	ax.set_xlim(0, total_w)
	ax.set_ylim(-5, H + cap + 1)
	ax.set_aspect("equal")
	ax.axis("off")
	OUT.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(OUT, dpi=110, facecolor=fig.get_facecolor())
	plt.close(fig)


def main() -> None:
	mask_labels, panel_labels = sketches(mask_texts()), sketches(panel_texts())
	bad = check(mask_labels, panel_labels)
	if bad:
		sys.exit("Not drawn:\n  " + "\n  ".join(bad))
	picture(mask_labels, panel_labels)
	print(f"checks pass; {OUT}")


if __name__ == "__main__":
	main()
