"""Secret on Legio: Noise Engineering's Legio (6HP) running Secret, in the series style.

Render-only, like alchemy_secret.py: the module is Noise Engineering's, so this is not a panel to print (the
slip-on face mask for the real module is legio_mask.py). Every position is Noise Engineering's own, from
`panel.svg` in the "Printable Panels" zip on their Legio page (read 2026-12-21), the same centres legio_mask.py
uses: a 30 x 128.5 mm panel, measured there from the left and TOP edges, converted here to y up from the bottom.

The labels are Secret's (eurorack_daisy_patch_init legio_chaos/src/engine.cpp), as the mask letters them:
the encoder CHAR (its job with both switches in the middle), knob 1 CHAOS and knob 2 TAME. The left switch is
PITCH up and WILD down, the two banks; the right switch TUNE up and ENV down. Jacks: the gate (Noise Engineering's
FSU) and the encoder's CV, which Secret takes as V/OCT, in silver; CV 1 (CHAOS) and CV 2 (TAME) in black; the
outputs in red. The two audio inputs are unused, so they are unlabelled. The LEDs are as Secret on Legio v1.1.0
plays with the left switch up: the left one white, the pitched bank, and the right one orange, Rossler's colour,
the bank's first model.

The Legio's mounting holes are inboard, at 7.74 and 22.98 mm, so the brand lines sit inside them: Secret between
the top pair and the encoder, Eight4aWish above the bottom pair.

Consumed by render/assemble.py (LAYOUT).
"""

PW, PH = 30.0, 128.5  # Noise Engineering's 6HP panel


def _p(x: float, y_top: float) -> tuple[float, float]:
    """Noise Engineering's panel.svg (y down from the top) -> panel coordinates (y up)."""
    return round(x, 3), round(PH - y_top, 3)


def _c(kind: str, x: float, y_top: float, label: str = "", **kw) -> dict:
    px, py = _p(x, y_top)
    return {"kind": kind, "x": px, "y": py, "label": label, **kw}


_KNOB = {"indicator_deg": 90.0}  # the series' plain dark knob, as on Chaos, Joy and Secret

LAYOUT = {
    "panel_w": PW, "panel_h": PH, "thickness": 2.0,
    "base_color": (0.028, 0.028, 0.032),
    "label_color": (0.92, 0.92, 0.93),
    "brand_top": "Secret",
    "brand_top_y": PH - 8.0,
    "brand_bottom": "Eight4aWish",
    "brand_bottom_y": 6.3,
    "brand_bottom_size": 2.8,
    "controls": [
        _c("led", 4.050, 14.402, color="white"),
        _c("led", 26.910, 14.402, color="orange"),
        _c("encoder", 15.480, 19.165, "CHAR"),
        _c("knob", 15.480, 37.262, "CHAOS", knob_kw=_KNOB),
        _c("knob", 15.480, 57.583, "TAME", knob_kw=_KNOB),
        # Three-way toggles: the upper name is the switch up, the lower one down; the middle is normal play.
        # Both sit near the edge, so their names move in towards the middle.
        _c("toggle", 4.050, 65.202, "WILD", label_above="PITCH", label_dx=0.8),
        _c("toggle", 26.910, 65.202, "ENV", label_above="TUNE", label_dx=-1.2),
        # Jacks. Nut colours as the series uses them: silver pitch and gate in, black CV in, red audio out.
        _c("jack", 15.480, 75.870, "GATE", nut="nut_silver"),
        _c("jack", 5.161, 82.982, "V/OCT", nut="nut_silver"),
        _c("jack", 24.846, 82.982, "TAME", nut="nut_black"),
        _c("jack", 15.480, 90.348, "CHAOS", nut="nut_black"),
        _c("jack", 5.161, 98.222, "", nut="nut_black"),
        _c("jack", 24.846, 98.222, "OUT-L", nut="nut_red"),
        _c("jack", 5.161, 112.192, "", nut="nut_black"),
        _c("jack", 24.846, 112.192, "OUT-R", nut="nut_red", label_dy=-6.5),  # up, clear of Eight4aWish
    ],
    "mounts": [_p(7.740, 3.001), _p(22.980, 3.001), _p(7.740, 125.501), _p(22.980, 125.501)],
}
