"""Soap dish that clamps onto the C-shaped lug of a shower riser rail.

The rail carries a horizontal C-shaped lug: 66 mm long, 35 mm across the
outside, 4.1 mm wall, 9.2 mm deep. The dish is a solid-based tray with that
shape voided out of its underside, so it sits down over the lug and is located
by both faces of the lug's wall.

Default layout (top view): the dish lies along the lug, back edge flush with
the root of the lug so nothing reaches behind it towards the rail and hose.

      rail  +--------------------------------------+
       ||   | .----------------.                   |
       ||===|(   C lug socket   )       dish       |   +X = front
       ||   | '----------------'                   |
            +--------------------------------------+
            back

  Z = 0 is the underside. The socket is cut up from Z = 0; the floor the soap
  ribs stand on is at Z = BASE_T.

The lug is only 66 mm of the dish's 120, so on its own the dish would tip off
the front. A keeper plate goes under the lug and screws up into the island in
the middle of the socket (2 x M3, 8 or 10 mm long). The socket is cut 0.4 mm
shallower than the lug, so the screws pinch the lug between the dish and the
keeper and the dish cannot lift, tip or slide.

The other layout, --across, turns the dish so its long side crosses the lug.
The soap then sits straight over the lug and it stays put without the keeper,
though the keeper still fits.

The socket is a complete ring groove, so it fits wherever the gap in the C is.
It runs out through the back edge, where the lug meets the rail.

Everything prints flat with no supports: the dish the right way up (the groove
roof is a ~5 mm bridge), the keeper with its screw-head recesses upwards.

Run:
    ./.venv/bin/python hardware/soap_dish.py

Export:
    ./.venv/bin/python hardware/soap_dish.py --stl exports/hardware/soap_dish.stl \\
        --keeper-stl exports/hardware/soap_dish_keeper.stl \\
        --fit-test-stl exports/hardware/soap_dish_fit_test.stl

The fit test is just the socket in a thin plate: print it with the keeper
first, to check the lug measurements, FIT_CLEARANCE and the clamp before
committing to the whole dish.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from build123d import (
    Axis,
    Circle,
    Plane,
    Pos,
    Rectangle,
    RectangleRounded,
    Rot,
    SlotOverall,
    chamfer,
    export_step,
    export_stl,
    extrude,
    fillet,
    offset,
)


def _ocp_port(default: int = 3939) -> int:
    try:
        raw = os.environ.get("OCP_VSCODE_PORT") or os.environ.get("OCP_PORT") or str(default)
        return int(raw)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# The lug on the rail (measured)
# ---------------------------------------------------------------------------
C_L     = 66.0   # mm, length of the C, along the direction it protrudes
C_W     = 35.0   # mm, outside width of the C
C_WALL  =  4.1   # mm, wall thickness of the C
C_DEPTH =  9.2   # mm, vertical depth of the C

# ---------------------------------------------------------------------------
# Keeper plate: goes under the C and screws up into the island
# ---------------------------------------------------------------------------
KEEPER        = True
KEEPER_T      =  3.0   # mm, plate thickness
KEEPER_PINCH  =  0.4   # mm the C stands proud of the underside, for the screws
                       # to take up
SCREW_SPACING = 24.0   # mm between the two screws, along the C
SCREW_PILOT_D =  2.8   # mm, hole in the island that an M3 screw cuts its thread in
SCREW_CLEAR_D =  3.4   # mm, M3 clearance through the keeper
SCREW_HEAD_D  =  6.5   # mm, recess for a pan or cap head
SCREW_HEAD_H  =  1.6   # mm, depth of that recess

# ---------------------------------------------------------------------------
# Socket
# ---------------------------------------------------------------------------
FIT_CLEARANCE = 0.3    # mm, added on every face of the lug's wall
SOCKET_EXTRA  = -KEEPER_PINCH if KEEPER else 0.3
                       # mm, socket depth beyond the C's. Without the keeper it
                       # is a little deeper, so the dish seats on the C.
ISLAND        = True   # True: ring groove (grips both faces of the wall).
                       # False: one open pocket the size of the C's outline
                       # (and no keeper: it screws into the island).
NECK_W        = C_W    # mm, width of the opening out through the back edge
ACROSS        = False  # False: C along the length of the dish.
                       # True: long side of the dish across the C.
BACK_OVERHANG = 0.0    # mm the dish reaches behind the root of the C.
                       # 0 = flush; negative stops the dish short of the root.
C_SHIFT       = 0.0    # mm, shift of the C along the back edge, off centre

# ---------------------------------------------------------------------------
# Dish
# ---------------------------------------------------------------------------
DISH_L       = 120.0   # mm, X
DISH_W       =  80.0   # mm, Y
CORNER_R     =  22.0   # mm, outside corner radius in plan
WALL         =   2.4   # mm, rim wall thickness
RIM_H        =  10.0   # mm, rim height above the floor
ROOF         =   2.4   # mm, solid material between the socket and the floor
BASE_CHAMFER =   1.2   # mm, around the underside
RIM_FILLET   =   0.8   # mm, top of the rim
FLOOR_FILLET =   3.0   # mm, floor into wall

BASE_T = C_DEPTH + SOCKET_EXTRA + ROOF   # floor height above the underside
HEIGHT = BASE_T + RIM_H

# Ribs the soap rests on. They run parallel to the C, one over each side of its
# wall, so the valleys between them fall clear of the socket and can drain.
RIB_PITCH = (C_W - C_WALL) / 2   # mm
RIB_W     =  3.0   # mm
RIB_H     =  2.5   # mm, half-round top
RIB_GAP   =  3.0   # mm, between rib ends and the wall, so water can run round
RIB_EDGE  = 10.0   # mm, no rib closer to the wall than this: the strip beyond
                   # it would be too narrow to drain

# Drain slots along every valley between ribs; any that would break into the
# socket or the wall is left out.
DRAIN_W      =  4.0   # mm
DRAIN_L      = 11.0   # mm, along the valley
DRAIN_PITCH  = 16.0   # mm, along the valley
DRAIN_MARGIN =  1.6   # mm, least material left between a slot and the socket

INNER_L = DISH_L - 2 * WALL
INNER_W = DISH_W - 2 * WALL
INNER_R = CORNER_R - WALL


def set_layout(across: bool) -> None:
    """Place the C: its centre, and the turn that points its root at the back edge."""
    global ACROSS, C_ANGLE, C_X, C_Y
    ACROSS = across
    if across:
        C_ANGLE = 90.0                                        # rail at -Y
        C_X, C_Y = C_SHIFT, -DISH_W / 2 + BACK_OVERHANG + C_L / 2
    else:
        C_ANGLE = 0.0                                         # rail at -X
        C_X, C_Y = -DISH_L / 2 + BACK_OVERHANG + C_L / 2, C_SHIFT


set_layout(ACROSS)


# ---------------------------------------------------------------------------
# 2D helpers
# ---------------------------------------------------------------------------
def _stadium(length: float, width: float):
    """Stadium face centred on the origin, long axis X."""
    if length - width < 1e-6:
        return Circle(width / 2)
    return SlotOverall(length, width)


def _on_c(part, z: float = 0.0):
    """Move a part drawn in the C's own frame (centre at origin, rail at -X)."""
    return Pos(C_X, C_Y, z) * Rot(0, 0, C_ANGLE) * part


def _socket_sketch():
    """Socket outline in the C's own frame."""
    c = FIT_CLEARANCE
    sk = _stadium(C_L + 2 * c, C_W + 2 * c)
    if NECK_W > 0:
        reach = DISH_L + DISH_W                      # far enough to leave the dish
        x_arc = -(C_L - C_W) / 2                     # centre of the rail-end arc
        sk += Pos(x_arc - reach / 2, 0) * Rectangle(reach, NECK_W + 2 * c)
    if ISLAND:
        sk -= _stadium(C_L - 2 * C_WALL - 2 * c, C_W - 2 * C_WALL - 2 * c)
    return sk


def _to_c_frame(x: float, y: float) -> tuple[float, float]:
    a = math.radians(-C_ANGLE)
    dx, dy = x - C_X, y - C_Y
    return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)


def _clear_of_socket(x: float, y: float, r: float) -> bool:
    """True if a disc of radius r at (x, y) keeps DRAIN_MARGIN off the socket."""
    px, py = _to_c_frame(x, y)
    half = (C_L - C_W) / 2
    d = math.hypot(px - max(-half, min(half, px)), py)   # distance to the C's spine
    r_out = C_W / 2 + FIT_CLEARANCE
    r_in = C_W / 2 - C_WALL - FIT_CLEARANCE if ISLAND else 0.0
    keep = r + DRAIN_MARGIN
    if d - keep < r_out and (d + keep > r_in or not ISLAND):
        return False
    if NECK_W > 0 and px < -half and abs(py) < NECK_W / 2 + FIT_CLEARANCE + keep:
        # in the neck channel, unless safely inside the island
        if not (ISLAND and d + keep <= r_in):
            return False
    return True


def _inside_floor(x: float, y: float, r: float) -> bool:
    """True if a disc of radius r at (x, y) sits on the flat of the floor."""
    qx = abs(x) - (INNER_L / 2 - INNER_R)
    qy = abs(y) - (INNER_W / 2 - INNER_R)
    sd = math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - INNER_R
    return sd <= -(FLOOR_FILLET + r + 0.5)


# Ribs and valleys run parallel to the C. "Along" is distance along them and
# "off" is distance off the dish centreline, whichever way the C lies.
def _xy(along: float, off: float) -> tuple[float, float]:
    return (off, along) if ACROSS else (along, off)


def _half_along() -> float:
    return (INNER_W if ACROSS else INNER_L) / 2


def _half_off() -> float:
    return (INNER_L if ACROSS else INNER_W) / 2


def rib_offsets() -> list[float]:
    k = int((_half_off() - RIB_EDGE) // RIB_PITCH)
    return [i * RIB_PITCH for i in range(-k, k + 1)]


def valley_offsets() -> list[float]:
    edge = _half_off() - FLOOR_FILLET
    bounds = [-edge, *rib_offsets(), edge]
    return [(a + b) / 2 for a, b in zip(bounds, bounds[1:])]


def drain_slots() -> list[tuple[float, float]]:
    """(x, y) of every drain slot that clears the socket and the walls."""
    r = DRAIN_W / 2
    half = (DRAIN_L - DRAIN_W) / 2
    n = int(_half_along() // DRAIN_PITCH) + 1
    out = []
    for off in valley_offsets():
        for i in range(-n, n + 1):
            pts = [_xy(i * DRAIN_PITCH + half * t / 4, off) for t in range(-4, 5)]
            if all(_inside_floor(*p, r) and _clear_of_socket(*p, r) for p in pts):
                out.append(_xy(i * DRAIN_PITCH, off))
    return out


def _drain_slot(grow: float = 0.0):
    return SlotOverall(DRAIN_L + grow, DRAIN_W + grow, rotation=90 if ACROSS else 0)


def _screw_points() -> list[tuple[float, float]]:
    """Screw centres in the C's own frame."""
    return [(-SCREW_SPACING / 2, 0.0), (SCREW_SPACING / 2, 0.0)]


def _has_keeper() -> bool:
    return KEEPER and ISLAND


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def socket_solid():
    """Everything cut out of the underside: the socket and the screw holes."""
    cut = _on_c(extrude(_socket_sketch(), C_DEPTH + SOCKET_EXTRA + 1), -1)
    if _has_keeper():
        pilot = extrude(Circle(SCREW_PILOT_D / 2), BASE_T - 1.6 + 1)
        for x, y in _screw_points():
            cut += _on_c(Pos(x, y) * pilot, -1)
    return cut


def build():
    # Tray
    body = extrude(RectangleRounded(DISH_L, DISH_W, CORNER_R), HEIGHT)
    body = chamfer(body.edges().group_by(Axis.Z)[0], BASE_CHAMFER)

    inner = RectangleRounded(INNER_L, INNER_W, INNER_R)
    cavity = Pos(0, 0, BASE_T) * extrude(inner, RIM_H + 1)
    cavity = fillet(cavity.edges().group_by(Axis.Z)[0], FLOOR_FILLET)
    body -= cavity
    body = fillet(body.edges().group_by(Axis.Z)[-1], RIM_FILLET)

    # Ribs: half-round bars along the floor, clipped short of the wall
    sink = 0.5
    straight = RIB_H - RIB_W / 2
    profile = Plane.YZ * (
        Pos(0, (straight - sink) / 2) * Rectangle(RIB_W, straight + sink)
        + Pos(0, straight) * Circle(RIB_W / 2)
    )
    bar = extrude(profile, DISH_L / 2, both=True)          # along X
    if ACROSS:
        bar = Rot(0, 0, 90) * bar
    clip = Pos(0, 0, BASE_T - sink) * extrude(
        offset(inner, amount=-RIB_GAP), sink + RIB_H
    )
    for off in rib_offsets():
        body += (Pos(*_xy(0, off), BASE_T) * bar) & clip

    # Socket for the lug
    body -= socket_solid()

    # Drain slots
    slot = extrude(_drain_slot(), BASE_T + 2)
    for x, y in drain_slots():
        body -= Pos(x, y, -1) * slot

    return body


def build_keeper():
    """Keeper plate, where it sits under the dish: top face against the C."""
    plate = _on_c(extrude(_stadium(C_L - 2, C_W), KEEPER_T), -KEEPER_T)
    for x, y in _screw_points():
        plate -= _on_c(Pos(x, y) * extrude(Circle(SCREW_CLEAR_D / 2), KEEPER_T + 2), -KEEPER_T - 1)
        plate -= _on_c(Pos(x, y) * extrude(Circle(SCREW_HEAD_D / 2), SCREW_HEAD_H + 1), -KEEPER_T - 1)
    # Carry the island's drain slots on down through the plate, a little oversize
    slot = extrude(_drain_slot(grow=1.0), KEEPER_T + 2)
    for x, y in drain_slots():
        px, py = _to_c_frame(x, y)
        if abs(px) < C_L / 2 and abs(py) < C_W / 2:
            plate -= Pos(x, y, -KEEPER_T - 1) * slot
    return Pos(0, 0, -KEEPER_PINCH) * plate


def keeper_for_print():
    """The keeper turned over onto the bed, screw-head recesses upwards."""
    plate = Rot(180, 0, 0) * build_keeper()
    return Pos(0, 0, -plate.bounding_box().min.Z) * plate


def build_fit_test():
    """The socket alone, in a plate the thickness of the dish base."""
    border = 4.0
    plate = _on_c(extrude(_stadium(C_L + 2 * border, C_W + 2 * border), BASE_T))
    return plate - socket_solid()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Soap dish for a shower-rail C lug")
    parser.add_argument("--across", action="store_true",
                        help="Long side of the dish across the C, not along it")
    parser.add_argument("--stl", type=Path, default=None, help="Export the dish as STL")
    parser.add_argument("--step", type=Path, default=None, help="Export the dish as STEP")
    parser.add_argument("--keeper-stl", type=Path, default=None,
                        help="Export the keeper plate as STL, turned over for printing")
    parser.add_argument("--fit-test-stl", type=Path, default=None,
                        help="Export the socket-only fit test as STL")
    parser.add_argument("--no-show", action="store_true",
                        help="Skip the OCP viewer")
    args = parser.parse_args()
    if args.across:
        set_layout(True)

    part = build()
    bb = part.bounding_box()
    print(f"Dish {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm, "
          f"{part.volume / 1000:.1f} cm3 solid, {len(drain_slots())} drain slots, "
          f"C {'across' if ACROSS else 'along'} the dish")

    if args.stl is not None:
        export_stl(part, args.stl)
        print(f"STL written to {args.stl}")
    if args.step is not None:
        export_step(part, args.step)
        print(f"STEP written to {args.step}")
    if args.keeper_stl is not None:
        if not _has_keeper():
            parser.error("--keeper-stl needs KEEPER and ISLAND both on")
        export_stl(keeper_for_print(), args.keeper_stl)
        print(f"Keeper STL written to {args.keeper_stl}")
    if args.fit_test_stl is not None:
        export_stl(build_fit_test(), args.fit_test_stl)
        print(f"Fit-test STL written to {args.fit_test_stl}")

    if args.no_show:
        return
    try:
        from ocp_vscode import Camera, show

        parts = [part, build_keeper()] if _has_keeper() else [part]
        show(*parts, reset_camera=Camera.RESET, grid=True, port=_ocp_port())
    except RuntimeError as ex:
        print("\nOCP viewer is not reachable.")
        print("- Open 'OCP CAD Viewer' in VS Code and ensure the backend is running.")
        print(f"\nDetails: {ex}")


if __name__ == "__main__":
    main()
