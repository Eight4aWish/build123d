# Eurorack faceplate generators

One build123d script per module. Most build a **base** solid plus a separate
**labels** solid for 2-colour printing, and share the same CLI:

```sh
./.venv/bin/python panels/<script>.py                       # view in OCP CAD Viewer
./.venv/bin/python panels/<script>.py --export-mode base   --stl base.stl
./.venv/bin/python panels/<script>.py --export-mode labels --stl labels.stl
./.venv/bin/python panels/<script>.py --template-svg out.svg   # 1:1 paper template
```

Run a script with `--help` for its own options (text mode, fit clearances, etc.).
Checked-in printables for these live in [../exports/panels/](../exports/panels/).

## PCB faceplates

[`kicad_faceplate.py`](kicad_faceplate.py) turns any of these scripts into a
KiCad board and a JLCPCB-ready gerber zip — same holes, same cutouts, same
labels, but as a black-solder-mask PCB with white silkscreen instead of a
two-colour print:

```sh
python3 panels/kicad_faceplate.py panels/daisy_braids.py \
    --outdir exports/pcb/joy_10hp --name joy_10hp --gerbers
```

It parses the panel script rather than importing it, so it needs nothing but
stock Python 3 (and `kicad-cli` for `--gerbers`). Output and ordering notes live
in [../exports/pcb/](../exports/pcb/).

## Modules

| Script | Module | Size / layout | Notes |
| --- | --- | --- | --- |
| `alchemy_secret.py` | Secret (Hermetic Alchemy Lab) | 12HP | Render-only `LAYOUT`, positions from Hermetic's KiCad panel template in the Alchemy SDK; the series' dark knob via `knob_kw` |
| `alchemy_wish.py` | Wish (Hermetic Alchemy Lab) | 12HP | Render-only `LAYOUT`: Secret's geometry with Wish's labels |
| `amyboard.py` | AMYboard | 10HP | Rebuilt from the assembled-panel photo |
| `daisy_braids.py` | Joy | 10HP, OLED | Braids macro-oscillator. Renamed from "DaisyBraids". PCB faceplate in [`../exports/pcb/joy_10hp/`](../exports/pcb/joy_10hp/) |
| `daisy_neural.py` | Mirth | 10HP, OLED | NAM captures, not-amps and filters. Labels MIX, MOD1, MOD2, MOD3, PATCH, as MultiOsc's: only MIX is named, and the OLED says what the MODs do (MOD3 is DRIVE today). Same holes as `daisy_braids.py` (Joy), different labels; renders with its RUN page on the OLED. PCB faceplate in [`../exports/pcb/mirth_10hp/`](../exports/pcb/mirth_10hp/) |
| `daisy_grids.py` | Sorrow | 10HP, OLED | Same hole layout as `daisy_intervalosc.py`, different labels. Renamed from "DaisyGrids" |
| `daisy_grids_kit.py` | Sorrow, kit page labelling | 10HP, OLED | For the video's control diagram only, not a manufacturing file. `daisy_grids.py` is the one to order |
| `daisy_wish_patch_init.py` | Wish on Daisy patch.Init() | 10HP | Sorrow's stock patch.init hole set with Wish's labels: PLAY above each pot, TONE below; B7 is named a button by hole (`button_holes`), as its FREEZE label is shared with gate in 2. PCB faceplate in [`../exports/pcb/wish_patch_init_10hp/`](../exports/pcb/wish_patch_init_10hp/) |
| `daisy_intervalosc.py` | IntervalOsc | 10HP | Same hole layout as `daisy_grids.py`, different labels. *Renamed from `daisy_intervalosc copy.py`* |
| `daisy_mfx.py` | Daisy Patch Init OLED (MFX) | 10HP | |
| `daisy_multiosc.py` | DaisyMultiOsc | 10HP, OLED | Based on `daisy_braids.py` (same holes), different labels |
| `duallpg.py` | DualLPG (N8Synth) | 10HP, 3×6 | Dual low-pass-gate layout |
| `esp32_clklinkrec.py` | ClkLinkRec (N8Synth, ESP32) | 4HP, 1×6 | Name maps to the matching eurorack firmware repo |
| `ksoloti_biggenes.py` | Ksoloti Big Genes (Elements) | ~20HP | Approximate, render-only |
| `legio_secret.py` | Secret on Legio (Noise Engineering's Legio) | 6HP | Render-only `LAYOUT` for the site, in the series style: hole centres are Noise Engineering's `panel.svg`, as `legio_mask.py`; Secret's names as the mask letters them. The Legio's mounting holes are inboard, so the brand lines sit inside them (`brand_top_y`, `brand_bottom_y`) |
| `legio_joy.py` | Joy on Legio (Noise Engineering's Legio) | 6HP | Render-only `LAYOUT` for the site, as `legio_secret.py`, with the same hole centres; Joy on Legio's names: TIMBRE, COLOR, FM AMT on the encoder, the bank halves 1-4 and 5-8, FM on In L |
| `legio_mask.py` | Face masks for Noise Engineering's Legio, one per firmware: Secret, Joy, and Noise Engineering's own Snare Legio (their names, no Eight4aWish lines) | 30 x 128.5 mm, 1.0 mm | **Draft: not yet checked on the module or printed.** Held by the rack screws like Boy's masks below, over the Legio's own panel. Hole centres are Noise Engineering's; opening sizes are scaled off a photograph, so check the 1:1 paper template first. Labels are Arial Bold at 3.2 mm (2.3 mm capitals), the name 4.0 mm, as Boy's masks; a label too wide for its gap is Arial Narrow Bold at the same size (`narrow`). Writes `legio_<app>_mask_base/labels.stl`, the template and a preview, `render/out/legio_masks/` |
| `mkikick.py` | mkikick | 6HP, 2×6 | Derives `FaceplateParams` from `teensy_expander.py` |
| `nanoesp32_corthex.py` | CortHex (N8Synth, Nano-ESP32) | 10HP, 3×6 | All 18 holes, no screen. Name maps to the matching eurorack repo |
| `patch_init_oled.py` | Daisy Patch Init + Grove 0.66" OLED | 10HP, OLED | **Face-down 2-colour + back-side stiffening ribs.** Superseded by the face-up recipe, kept for the rib/assembly demo — see note below |
| `p4_gesture.py` | Health, dropped for now: gesture control is an app on Boy Rev B (analogue board Rev B, ESP32-P4). The panel was already on order | 10HP, 3x6 | `LAYOUT` panel on the N8Synth deck with Boy's Rev A geometry: encoder and two buttons, X/Y/Z pots, both hands' X/Y/Z outs, audio, RST, CLK. PCB faceplate in [`../exports/pcb/p4_gesture_10hp/`](../exports/pcb/p4_gesture_10hp/); no printable STL yet |
| `p4_gesture_mask.py` | A face mask for Health's panel, for a Retrospective app | 10HP | **Mock-up** (2026-12-20), for judging the layout: no firmware, not printed. Every position is read from `p4_gesture.py`'s `LAYOUT`; it checks each label against the holes, rack slots, edge and neighbours. Writes `render/out/health_masks/retrospective_mask.png` |
| `pico2w_onclite.py` | OnCLite (N8Synth 6HP, Pico 2 W) | 6HP, 2×N | Name maps to the matching eurorack repo; docstring/argparse text still say generic "N8Synth 6HP" |
| `seed_panel.py` | Seeed XIAO RP2040 | 8HP Intellijel 1U | Tactile switch + 3 mm LED; includes retainer fit variants |
| `seed_recorder_panel.py` | Seed Recorder | 8HP Intellijel 1U | |
| `teensy_secret.py` | Secret (Teensy), once Chaos (the file was `teensy_chaos.py`) | 10HP, 3×6 | Derived from a KiCad/PCBNEW label-template SVG. Lettered for the Secret firmware since 2026-12-10 (TUNE, CHAOS, CHAR, TAME from the top); printables are `exports/panels/teensy_secret_base.stl` and `teensy_secret_labels.stl`, and the Chaos ones are in `exports/panels/old/` |
| `teensy_expander.py` | Teensy Expander | 6HP, 2×N | Based on N8Synth 6HP. Retired with Move companion, 2026-11-05 |
| `teensy_move.py` | Move companion (printed "Boy"), retired 2026-11-05 | 10HP, 3×6 | Derived from a KiCad/PCBNEW label-template SVG. Renamed from "TeensyMove" (trademark). Boy Rev A's panel inherits from it |
| `teensy_move_reva.py` | Boy on the analogue board Rev A | 10HP, 3×6 | Subclasses Boy's `FaceplateParams`: a 7.5 mm encoder hole in place of MENU's button, the screen 1 mm further left, the Rev A labels. Deck layout: eurorack_electronics `docs/analogue_board_bringup.md`, stage 8 |
| `teensy_move_reva_mask.py` | Face masks for Boy Rev A, one per app: Move, Warps, Chordal | 50.5 x 128.5 mm, 1.0 mm | David's design (2026-11-21): the panel's full size, held by the panel's own four rack screws, it replaces every label and puts the app's name where the panel says Boy. Holes clear the jack nuts and the 10 mm encoder knob, so it goes on with the knob fitted; MENU sits just above the encoder. The screen and its four screws share one bay, open to the left edge (round holes there left slivers). Placed from `teensy_move_reva.py`'s own geometry; checks every label and every web of mask (1 mm) before writing. Writes `boy_<app>_mask_base/labels.stl`, a 1:1 paper template of all of them and a preview, `render/out/boy_masks/` |
| `teensy_move_reva_mask_old.py` | The 5 Nov masks (Warps, Chordal), superseded | 49.9 x 97 mm, 1.6 mm | A card over the CV and gate jacks only, on thumbscrews in the two lower slots. Kept as the record; writes to `exports/panels/old/` |
| `tiliqua.py` | Tiliqua (apf.audio) | 6HP | Render-only, like `ksoloti_biggenes.py`: their product and their panel, modelled so it can appear in the same visual language. Measured from their published CAD |

> Note: `teensy_secret.py`, `teensy_move.py` and `teensy_move_reva.py` have no default
> export paths — export with explicit `--stl-base`/`--stl-labels` paths, named after the
> product (`chaos_*.stl`, `boy_*.stl`, `boy2_*.stl`).

## Ribbed panel + raised lettering (`patch_init_oled.py`)

Template for the Patch-Init/OLED family. It prints as **two parts**: a face-up panel with
raised letters, and a stiffening rib grid you glue to its back.

```sh
./.venv/bin/python panels/patch_init_oled.py \
    --stl-base exports/panels/patch_init_oled_panel.stl \
    --stl-ribs exports/panels/patch_init_oled_ribgrid.stl
```

**Why two parts.** Ribs can only print pointing *up*, so an integrated rib grid forces the
panel **face-down** — which puts the lettering on the bed, where the over-extruded first
layer squashes the thin letter voids and the small counters (the holes in O/D/R) lift off
as isolated islands. Every face-down lettering trick fights that. Printing the panel
**face-up** instead puts the letters on *top*, laid last onto solid material: crisp, and
trivially sliceable. The ribs then simply become their own part.

- **Panel (`emboss`, the default).** Flat back on the bed, letters raised `label_height`
  proud of the front. They're the only geometry above `z = thickness`, so **one
  height-based filament change at `Z = thickness` (2.0 mm)** prints them white — no AMS,
  no per-region colour, no multi-part assembly in the slicer.
- **Rib grid (`--stl-ribs`).** Exported with its **glue face on the bed** (flat and smooth
  for a good bond) and already mirrored into the panel's back-view, so you lift it straight
  off the plate and set it glue-face-down on the panel back, ribs standing away into the
  case. Glue the *whole* footprint — a rib only stiffens the panel if the bond transfers
  shear, so spots of glue do very little.
- **Layout.** KiCad hole data is run through a 180° `phys()` flip to the real mounted layout
  (**pots at the top, jacks at the bottom**, MOD 1 top-left, OUT-R bottom-right).
- **Label size.** `label_size` is 4.0 mm — the largest that still fits every label inside the
  12.17 mm jack pitch. Its 0.58 mm stems are ~2.6× a 0.22 mm line width; 3.2 mm gave only
  ~2.1× and printed mushy.
- **Ribs.** A lattice trimmed by **rectangular** keep-outs around every jack / pot / OLED
  board / SD slot / LED, kept clear of the top/bottom rack-rail border. Ribs sit on explicit
  centrelines (`rib_v` verticals as `(x, y_start, y_end)`, `rib_h` horizontals as
  `(y, x_start, x_end)`, physical/mounted coords). Tune those plus `rib_height`,
  `rib_thickness`, `rail_margin`, `rib_keepout_clearance`, the `*_body` footprints and
  `mount_keepout_r`; disable with `--no-ribs`.
- Running it shows the panel **plus the rib grid and preview models** of the mounted
  jacks/pots/OLED, so you can check the ribs clear the hardware. `--no-preview` hides them.

### Other text modes (face-down, not recommended)
`--text-mode inlay` (flush white inlay filling front-face pockets) and `--text-mode deboss`
(recessed letters revealed by two whole-layer filament changes, or paint-filled) both print
face-down and both suffer the squashed-first-layer problem above. Kept for reference.

```sh
./.venv/bin/python panels/patch_init_oled.py                              # view assembly + ribs + parts
./.venv/bin/python panels/patch_init_oled.py --stl-base base.stl --stl-labels labels.stl
```

In Bambu Studio: import both STLs together (keep positions), assign **white → labels,
black → base**, and print **by object with a Z hop / clearance** so the toolhead can't drag
the freshly-laid white letters before the black locks them in. No supports — the ribs are
raised features on the upward (back) face.

The `build_base` / `build_labels` / `build_ribs` / `build_components` functions take the hole
list + label tuples as arguments, so the other Patch-Init/OLED panels can import them and pass
their own labels/branding while keeping the face-down + rib behaviour.
