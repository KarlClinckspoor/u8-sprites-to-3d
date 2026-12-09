# Beren (shape 192): first sample models (2026-12-08)

Beren is NPC 32, the town sorcerer of Tenebrae (usecode class 1056), drawn with shape 192: 325
frames, 25 actions, the same 8 directions × 9 walk steps as the Avatar. No 3D model of him
survives. Both passes use the Avatar's calibrated camera (`../feasibility/u8cam.py`) and line the
views up by the hot spot only. His volume comes out 2.68 units tall, the Avatar's height, which
supports the guess that Origin rendered every actor with the same camera.

## Pass A: visual hull, coloured (`beren_hull.py`)
His 8 standing sprites → hull (0.02-unit voxels) → marching cubes → each vertex coloured from the
views that see it squarely. Unseen undersides (16%) take the nearest seen colour. It reads as
Beren (blond hair, red vest, bare arms, grey trousers, dark boots), but it is the usual 8-view
slab: the arms are stuck to the body and the voxels leave stair-steps.

## Pass B: the Avatar's parts, re-proportioned and posed (`template_fit.py`, `template_mesh.py`)
The Avatar's rig without the backpack and sword. Fitted: 8 shared log-scales (overall, head, arm,
forearm, leg, shin, torso width and depth) and one pose per walk step (steps 0, 3, 6, each started
from the best-matching Avatar walk pose), shape and pose in turn, soft-L1 loss.

| | Silhouette IoU, fitted steps | Held-out step 8 |
|---|---|---|
| Avatar as is (library pose) | 0.56–0.67 | |
| pose fitted, Avatar proportions | 0.66–0.71 | 0.708 |
| pose and shape fitted | 0.69–0.73 | 0.749 |
| (the Avatar against his own sprites) | ≈ 0.88 | |

Fitted proportions after 3 rounds (still drifting): overall 0.84, head 1.04, arm 1.31, forearm
1.12, leg 1.12, shin 1.20, torso width 1.37, depth 1.25.

The proportions carry over to a step they were not fitted on (0.708 → 0.749), but the gap to 0.88
is real and visible (`renders/template_vs_sprites.png`, kept local). The legs, stride and head
placement match. The torso bloats and the arms merge into it, probably to cover what the template
lacks (the mace on his back, arms held away from the body). The colour transfer then paints the
arms with the vest, and the head is still the Avatar's helmet box. **The result is the Avatar's
body in Beren's colours, not Beren.**

## What would fix it
- **Missing parts:** add the mace (a cylinder and a head on his back) so the torso doesn't grow to
  cover it. Give the template a bare head instead of the helmet.
- **Proportion priors:** penalise the torso scales; let the hull (pass A) bound the template from outside.
- **Colour:** take each vertex's colour from its single most frontal view instead of averaging
  views (averaging blurs 1–2 px registration errors). Check visibility with the posed template
  itself, part by part, so that arms do not take torso pixels.
- **Combine the passes:** start from the hull, but keep the template's articulation, e.g. deform
  the template's surface towards the hull where the two disagree by more than a pixel.
