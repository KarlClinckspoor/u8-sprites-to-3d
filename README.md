# Ultima VIII sprites → 3D: a feasibility study

Can the low-resolution pre-rendered sprites of *Ultima VIII: Pagan* (1994) be turned back into
3D models? We test it on the Avatar, for whom a 3D model survives (`U8Avatar.fbx`), so every
step can be scored against the true answer. The first real target afterwards is Beren, an NPC
with no surviving model.

**Results so far, good and bad:** [`feasibility/README.md`](feasibility/README.md).

## Findings in one page
1. **The surviving FBX is Origin's own render scene for the walk.** Its camera jumps between 8
   azimuths 45° apart at an elevation of 26.65° and replays the walk cycle at each stop. From it we
   recovered the sprite camera exactly: orthographic, game direction = (3 + k) mod 8, sprite
   pixels stretched 1.26× horizontally. Re-projecting the true mesh matches all 72 walk sprites at
   a mean IoU of 0.88 ([`feasibility/u8cam.py`](feasibility/u8cam.py)).
2. **The visual hull from the 8 sprites works but is coarse.** It is within about 1 px of the true
   surface and keeps 91–97% of the true volume, but it is 1.3–1.4× too big: the arms merge into
   the torso, and the torso's cross-section becomes an octagon. A held-out view is predicted at
   IoU 0.82–0.85. Registration by the hot spot alone (all a model-less NPC has) is good to 1–2.6 px.
3. **The silhouettes are used up.** The black outline is part of the silhouette, so stripping it
   hurts. Colour-consistency carving gains little (IoU +0.01). Symmetry does not hold in walk poses.
4. **Pose recovery by fitting the rigid parts** lands at the sprites' noise level (about 1 px
   vertex error, about 10° per joint) **only from a good starting guess** (the best match from a
   pose library). From a wrong start (the other leg forward) the local fit fails, ending 5–9 px
   off.

The verdict: rebuilding shape from silhouettes alone tops out at a coarse blob. The way forward
is a template (the Avatar's rigid, re-proportioned parts) fitted to sprites with library-seeded
poses.

## Contents
- `feasibility/`: the analysis code (Python, numpy/scipy) and the reports (`*_report*.json`)
- `feasibility/blender/`: Blender scripts (5.3) that read the FBX, track the camera, render it and export the parts
- `patches/u8edit-export-sprites.patch`: `u8edit --export-sprites`, a headless exporter for actor
  shapes by action × direction × step (it reads `ANIM.DAT`), against the Ultima8_Decomp editor

## What is not here
No game data and no 3D model: neither Origin's sprites nor the Avatar model, nor any mesh or
voxel data derived from them. To reproduce, you need your own copy of Ultima VIII (run
`u8edit --export-sprites export --shapes 1`) and `U8Avatar.fbx`.
