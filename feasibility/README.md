# Feasibility: Avatar sprites ↔ 3D model (2026-12-08)

## Data
- Sprites: `../export/shape_0001`, from `u8edit --export-sprites` (branch `sprite-export`,
  worktree `U8/Ultima8_Decomp-sprites`).
- Model: `../U8Avatar.fbx`. **It is Origin's production scene for the walk:** `camera01` jumps
  between 8 azimuths 45° apart at elevation 26.65°, and the walk cycle replays at each stop.
  The scene was keyed at 30 fps and imported at 25: original frame n = Blender frame 1 + n·25/30.
  That gives 80 frames, 10 per camera stop.

## Calibration (model → sprites)
| | |
|---|---|
| Camera | orthographic, elevation 26.65°, camera azimuth 45·k (k = 0 on −Y looking +Y) |
| Direction | game dir = (3 + k) mod 8 (dir 3 faces the viewer, dir 7 shows the back) |
| Step | game walk step j = original frame 10k + 1 + ((j+1) mod 9); the 10th frame of a stop repeats the 1st |
| Pixels | anisotropic: 0.0406 units/px across, 0.0513 units/px down (a 1.26 horizontal stretch) |
| Fit | true mesh re-projected vs all 72 walk sprites: **mean IoU 0.880** (0.84–0.94 per view) |

The camera is in `u8cam.py`. The scripts that found it are in `blender/`: `camtrack.py`,
`render80.py` and `match3.py`/`final.py`; `check_cam.py` fits the per-view offsets (`offsets.json`).

## Reconstruction (sprites → model): the visual hull of each walk pose
`hull.py` (results in `hull_report.json`; pictures from `viz.py`). Voxels are 0.02 units. "Solid"
is the true mesh carved from 60 directions over the whole sphere. Excess = mean distance of the
hull's surface from the true solid, in sprite pixels.

| Volume built from | volume vs true | IoU | completeness | excess |
|---|---|---|---|---|
| 8 game sprites, per-view offsets fitted from the model | 1.30–1.41× | 0.63–0.71 | 0.91–0.97 | 0.75–0.98 px |
| 8 game sprites, hot spot only (what Beren will have) | 1.10–1.34× | 0.63–0.70 | 0.84–0.95 | 0.66–0.95 px |
| 8 perfect renders at sprite resolution (upper bound) | 1.19–1.28× | 0.76–0.81 | 0.98–0.99 | 0.47–0.63 px |

- **Held-out view** (build from 7 sprites, predict the 8th): IoU 0.82–0.85, close to what the true
  mesh itself scores (0.88).
- **Hot spot registration:** the 8 hot spots fit one 3D point to within 0.8–2.6 px (worst
  mid-stride). Usable, but the per-view offsets carve away 5–15% less of the true shape.
- **What the picture shows** (`viz_pose0.png`): the head, legs, stride and backpack come out right.
  The arms merge into the torso, and the torso's cross-section becomes an octagon, as expected
  from 8 views around one axis. The sprite volume is fatter than the perfect-render one, mostly
  from the sprites' 1 px dark outline.

## Verdict
Feasible, but the silhouettes alone give a correct, coarse blob, within about a pixel of the true
surface. Detail (arms apart from the body, a real torso shape) has to come from priors. Next:
1. Remove the outline (shrink the masks by the dark border pixels), then add photo-consistency
   (colour) carving and the left–right symmetry prior.
2. Pose fitting: the Avatar is rigid parts in a hierarchy (`Object03` → limbs). Fit the part
   rotations to the sprites of the other actions (the "model → postures" step).
3. For Beren: start from the Avatar's parts, re-proportion and pose them to fit Beren's
   silhouettes and colours, with the visual hull as a constraint, instead of free voxels.

## Step 1 (2026-12-08): outline, colour carving, symmetry
- **The black outline is not extra.** Every edge pixel of a sprite is pure black (luminance 0),
  but it covers the body's own edge, not a border around it. The true mesh matches the raw sprites
  best when a pixel counts as covered at ≥ 30% coverage (IoU 0.894). Stripping the outline drops
  that to 0.80. Keep the masks as they are (`outline.py`, `cov.py`).
- **The sprites are the model's size.** At ≥ 30% coverage, a sprite and the re-projected mesh have
  the same pixel count (±3%). They disagree on about 70 edge pixels per view, roughly half on each
  side. The 8-view bound in the sprites' own convention (mesh rendered at ≥ 30% coverage) is
  volume 1.31×, IoU 0.75. The sprite hull (1.41×, 0.68) is close to it; the remaining gap is that
  edge noise.
- **Colour carving** (`carve_color.py`; chromaticity only, because Origin's lights turn with the
  camera): a small gain at a loose threshold (tau 0.20: pose 0 IoU 0.676 → 0.685, excess 0.83 →
  0.76 px). Tighter thresholds carve away real body faster than bloat (tau 0.05: completeness
  0.85). Eight views at this resolution leave little for colour to decide.
- **Symmetry:** not applicable to the walk. The gait is asymmetric frame by frame, and the
  backpack and scabbard are one-sided. It could help for the stand pose, but the FBX has no stand
  pose to score it against.

**Conclusion:** the silhouettes are used up. The hull is near what 8 views can give. Further
detail has to come from a shape prior: fitting the Avatar's rigid parts (step 2), which Beren
then inherits (step 3).

## Step 2 (2026-12-08): fitting the rigid parts (pose recovery)
`fit_pose.py`, `fit_library.py`; parts and the hierarchy come from `blender/parts.py`.

- **The rig is purely rotational.** Every child keeps a fixed offset from its parent across the
  walk, and the torso translates but never turns. Fitted parameters: root translation and
  rotation (tilt strongly penalised), 14 joints (hips, ankles, shoulders and wrists with 3 degrees
  of freedom; knees, elbows and toes as hinges on their main axis of motion in the Avatar's rig).
  Fingers, pads and torso pieces ride along. Registration: the hot spot only.
- **Noise floor.** The sprites differ from renders of this model by about 1 px at the edges, so
  the silhouette loss scores the *true* pose worse than a fitted wrong one (cost 1.83 against
  0.62 on step 0, even with per-view offsets from the model). The walk's average pose is already
  1.2 px from every step, so a fit that starts there cannot show improvement.
- **From a wrong start the local fit fails.** Starting from the opposite phase (the other leg
  forward), 4 of 9 steps end 5–9 px off, with joints 40–80° wrong (`fit_report_opposite.json`).
  Silhouette gradients cannot swing a leg through the other one.
- **Starting from a pose library works.** Choose the best-matching of the *other* 8 walk poses by
  silhouette, then refine. Final vertex error 0.73–2.18 px (median 1.4), better than the start in
  7 of 9 steps, joint error 9–13°, mostly in toes and wrists (`fit_report_library.json`).

| Start | Final vertex error (px) | Final joint error (°) |
|---|---|---|
| average walk pose | ≈ 1.4 (start 1.2) | ≈ 10 |
| opposite phase | 1.4–8.8 | 11–79 |
| best library pose (leave-one-out) | 0.73–2.18 | 9–13 |

**What this means.** Recovering poses needs a good guess first, then refinement, and lands at the
sprites' own noise level (about 1 px). For the Avatar's other actions, the library can grow as it
goes: each fitted frame seeds the next frame of the same action. For Beren, the library is the
Avatar's fitted poses, since NPC animations reuse the same actions.
