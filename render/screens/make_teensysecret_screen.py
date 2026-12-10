"""Generate the Teensy module's OLED screen (128x64) as an emissive texture: Secret's play screen.

Drawn as eurorack_modules/src/teensy_chaos/main.cpp draws it, from the engine itself:

  A1 [ the last 96 points of the voice, top 32 rows ]  6%     bank and place; peak audio load
  ROSSLER                                            (y=34)   the model (GATE at x=104 when gated)
  c:5.70      a:0.20                                 (y=44)   CHAOS and CHAR, with the model's labels
  27.5Hz      TAME 0.00                              (y=54)   the pitch playing, and TAME

The points, the labels and the plot window come from chaos_core's `tools/screentake.cpp`,
which plays the model through Voice::setPitch() as the firmware does and samples it once per
pass of the firmware's loop (four ADS1115 conversions, about 4.65 ms). It is built here from
the sibling repo eurorack_daisy_patch_init. The setting is bank A's first model, Rössler, with
TAME at 0 and TUNE fully down (27.5 Hz): the loop then catches about eight points a turn, so
the 96 dots trace the spiral. At 155 Hz (TUNE at noon) it catches under two a turn and the
same screen is a scatter of dots.

The load figure is David's reading off the module's own screen on 2026-12-10, on Rössler with
TUNE low: 6%. Worked out from the equations alone (one step a sample at the 230 cycles a
Rössler step costs, over the 13,605 cycles in a sample) it would be 2%; the rest is the audio
library's fixed work, which the screen's figure includes.

Until 2026-12-10 this drew the Chaos firmware's screen (LORENZ, r, s, dt, dp); that is in git
history.

Output: render/out/teensy_secret/teensy_secret_screen.png
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oled_font import draw_string, load_font  # noqa: E402

W, H = 128, 64
SCALE = 6
ON = (225, 238, 255)
OFF = (0, 0, 0)
PLOT_W, PLOT_H = 128, 32

CHAOS_CORE = Path.home() / "GitHub" / "eurorack_daisy_patch_init" / "common" / "chaos_core"

# What the screen shows: bank A, first place.
MODEL, BANK, SLOT = 0, "A", 1
CHAOS, CHAR, HZ, TAME = 5.7, 0.2, 27.5, 0.0     # Rössler's c and a; TUNE fully down (A0)
LOAD_PERCENT = 6                                 # read off the module's screen (David, 2026-12-10)


def take() -> dict:
    """Build and run chaos_core's screentake for the setting above."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "screentake"
        subprocess.run(
            ["g++", "-O2", "-std=c++17", "-I", "include", "-I", "tools",
             "tools/screentake.cpp", "src/Registry.cpp", "-o", str(exe)],
            cwd=CHAOS_CORE, check=True)
        out = subprocess.run([str(exe), str(MODEL), str(CHAOS), str(CHAR), str(HZ), str(TAME)],
                             check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def main() -> None:
    t = take()
    font = load_font()
    img = Image.new("1", (W, H), 0)
    px = img.load()

    # The trail, through the model's plot window, Y flipped: as the firmware.
    for gx, gy in t["points"]:
        sx = int(min(max((gx - t["xMin"]) * (PLOT_W - 1) / t["xRange"], 0), PLOT_W - 1))
        sy = (gy - t["yMin"]) * (PLOT_H - 1) / t["yRange"]
        sy = int(min(max(PLOT_H - 1 - sy, 0), PLOT_H - 1))
        px[sx, sy] = 1

    def clear(x0: int, y0: int, w: int, h: int) -> None:
        for y in range(y0, y0 + h):
            for x in range(max(x0, 0), min(x0 + w, W)):
                px[x, y] = 0

    # Bank and place, top-left over the plot.
    clear(0, 0, 14, 8)
    draw_string(px, 0, 0, f"{BANK}{SLOT}", font)

    # Peak audio load, top-right over the plot.
    cpu = f"{LOAD_PERCENT}%"
    w = len(cpu) * 6
    clear(127 - w, 0, w + 1, 8)
    draw_string(px, 128 - w, 0, cpu, font)

    draw_string(px, 0, 34, t["name"], font)
    draw_string(px, 0, 44, f"{t['chaosLabel']}:{t['chaos']:.2f}", font)
    draw_string(px, 64, 44, f"{t['charLabel']}:{t['char']:.2f}", font)
    hz = t["playedHz"]
    draw_string(px, 0, 54, (f"{hz:.1f}" if hz < 1000 else f"{round(hz)}") + "Hz", font)
    draw_string(px, 64, 54, f"TAME {t['tame']:.2f}", font)

    big = img.resize((W * SCALE, H * SCALE), Image.NEAREST)
    rgb = Image.new("RGB", big.size, OFF)
    mask = big.convert("L").point(lambda v: 255 if v > 127 else 0)
    rgb.paste(Image.new("RGB", big.size, ON), (0, 0), mask)

    out_dir = Path(__file__).resolve().parents[1] / "out" / "teensy_secret"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "teensy_secret_screen.png"
    rgb.save(out)
    print(f"wrote {out}  ({rgb.size[0]}x{rgb.size[1]}), load {cpu}, {t['name']} at {hz:.1f} Hz")


if __name__ == "__main__":
    main()
