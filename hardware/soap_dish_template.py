"""1:1 paper template of the soap dish layouts, to try on the rail before printing.

One A4 landscape page with both layouts of hardware/soap_dish.py in plan, at
the size it is currently set to, the rail at the top of each:

  A  the dish lying along the C (held by the keeper plate)
  B  the dish lying across the C (--across)

Print at 100 % ("actual size", not "fit to page") and check the 100 mm bar
with a ruler. Cut each outline out and lay it on the C.

Run:
    ./.venv/bin/python hardware/soap_dish_template.py
    ./.venv/bin/python hardware/soap_dish_template.py --pdf exports/hardware/soap_dish_template.pdf
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).parent))
import soap_dish as sd

PAGE_W, PAGE_H = 297.0, 210.0   # mm, A4 landscape
ROOT_Y = 165.0                  # mm up the page: the root of the C, both layouts
MM = 72 / 25.4                  # points per mm, for line widths

# (title, C along the dish?, dish length, dish width, mm behind the root of the C)
DESIGNS = [
    ("A  along the C", True, sd.DISH_L, sd.DISH_W, sd.BACK_OVERHANG),
    ("B  across the C", False, sd.DISH_L, sd.DISH_W, sd.BACK_OVERHANG),
]


def _arc(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def rounded_rect(x0, y0, x1, y1, r):
    """Corner points of a rounded rectangle, anticlockwise."""
    return (_arc(x1 - r, y0 + r, r, -90, 0) + _arc(x1 - r, y1 - r, r, 0, 90)
            + _arc(x0 + r, y1 - r, r, 90, 180) + _arc(x0 + r, y0 + r, r, 180, 270))


def stadium(cx, y_top, width, length):
    """Stadium hanging down the page from y_top, long axis vertical."""
    r = width / 2
    return _arc(cx, y_top - r, r, 0, 180) + _arc(cx, y_top - length + r, r, 180, 360)


def draw(ax, cx, title, along, dish_l, dish_w, overhang):
    across_w = dish_w if along else dish_l      # across the C
    out = dish_l if along else dish_w           # along the C, out from the rail
    top, bottom = ROOT_Y + overhang, ROOT_Y + overhang - out
    left, right = cx - across_w / 2, cx + across_w / 2
    tip = ROOT_Y - sd.C_L

    # Dish outline, and the part of it behind the root of the C
    outline = rounded_rect(left, bottom, right, top, sd.CORNER_R)
    if overhang > 0:
        behind = [(x, max(y, ROOT_Y)) for x, y in outline]
        ax.add_patch(Polygon(behind, closed=True, fc="#f3b4b4", ec="none"))
    ax.add_patch(Polygon(outline, closed=True, fc="none", ec="black", lw=0.5 * MM))
    w = sd.WALL
    ax.add_patch(Polygon(rounded_rect(left + w, bottom + w, right - w, top - w, sd.CORNER_R - w),
                         closed=True, fc="none", ec="0.55", lw=0.2 * MM))

    # The C as measured: outside, then the hollow inside its wall
    ax.add_patch(Polygon(stadium(cx, ROOT_Y, sd.C_W, sd.C_L),
                         closed=True, fc="0.8", ec="black", lw=0.35 * MM))
    t = sd.C_WALL
    ax.add_patch(Polygon(stadium(cx, ROOT_Y - t, sd.C_W - 2 * t, sd.C_L - 2 * t),
                         closed=True, fc="white", ec="black", lw=0.35 * MM))

    # Centre lines of the C
    mid = ROOT_Y - sd.C_L / 2
    ax.plot([cx, cx], [bottom - 3, top + 3], color="0.35", lw=0.15 * MM, dashes=(8, 3, 2, 3))
    ax.plot([cx - 12, cx + 12], [mid, mid], color="0.35", lw=0.15 * MM, dashes=(8, 3, 2, 3))

    def note(y, text, **kw):
        ax.text(cx, y, text, ha="center", va="center", fontsize=8, **kw)

    note(top + 9, title, fontweight="bold")
    if overhang > 0:
        ax.text(right + 2, ROOT_Y + overhang / 2, f"{overhang:.1f} mm behind\nthe root of the C",
                ha="left", va="center", fontsize=7, color="#a02020")
    ax.text(cx + sd.C_W / 2 + 2, mid, "C", ha="left", va="center", fontsize=8)
    note((tip + bottom) / 2 if tip - bottom > 12 else bottom + 5, "FRONT", color="0.4")
    note(bottom - 6, f"dish {out:.0f} mm along the C, {across_w:.0f} mm across it")
    note(bottom - 11, f"{tip - bottom:.1f} mm past the tip of the C, "
                      f"{(across_w - sd.C_W) / 2:.1f} mm each side of it")


def build(pdf: Path, png: Path | None = None) -> None:
    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(15, 198, "Soap dish on the shower-rail C: paper template, 1:1",
            fontsize=11, fontweight="bold", va="center")
    ax.text(15, 192.5, "Print at 100 % (actual size). Cut each outline out and lay it on the C, "
            "grey ring over the C, dashed line at the rail.", fontsize=8, va="center")

    # The root of the C, shared by both layouts
    ax.plot([12, PAGE_W - 12], [ROOT_Y, ROOT_Y], color="#a02020", lw=0.25 * MM, dashes=(5, 3))
    ax.text(PAGE_W - 12, ROOT_Y + 1.5, "root of the C: rail and hose behind this line",
            ha="right", va="bottom", fontsize=7, color="#a02020")

    for cx, design in zip((75.0, 200.0), DESIGNS):
        draw(ax, cx, *design)

    # Scale check
    x0, y0 = 150.0, 22.0
    ax.plot([x0, x0 + 100], [y0, y0], color="black", lw=0.3 * MM)
    for i in range(11):
        ax.plot([x0 + 10 * i] * 2, [y0, y0 + (3 if i % 5 == 0 else 1.5)], color="black", lw=0.3 * MM)
    ax.text(x0 + 50, y0 - 4, "this bar must measure 100 mm", ha="center", va="center", fontsize=8)

    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf)
    if png is not None:
        fig.savefig(png, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="1:1 A4 paper template of the soap dish layouts")
    parser.add_argument("--pdf", type=Path, default=Path("exports/hardware/soap_dish_template.pdf"))
    parser.add_argument("--png", type=Path, default=None, help="Also write a preview image")
    args = parser.parse_args()
    build(args.pdf, args.png)
    print(f"Template written to {args.pdf}")


if __name__ == "__main__":
    main()
