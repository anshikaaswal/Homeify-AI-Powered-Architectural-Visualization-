# Local floor-plan to 3D interior engine

The app's default image-to-3D provider. It turns an uploaded top-down floor
plan into a complete, furnished GLB on the CPU, without an API key or GPU:
connected walls with door/window openings, room floors, a removable ceiling,
curtains, skirting, lighting, rugs, art, and scaled furniture.

## How it works

```text
PNG/JPG/WebP
   -> ink normalisation (black structure on neutral grey)
   -> ResNet34-UNet segmentation (floor / wall / door / window)
   -> free-space room extraction, doorway closure, and label merging
   -> heuristic room classification (living / kitchen / dining / bedroom / bathroom)
   -> connected wall network with real door and window cuts
   -> per-room procedural floors, ceiling, curtains, and skirting
   -> furniture placement with wall, door, and clearance checks
   -> GLB with PBR materials, emissive lighting, and interior-view markers
```

The longest axis of the building envelope is normalised to ~12 m so wall
heights look architecturally plausible regardless of upload resolution. The
envelope is found by flood-filling the sealed wall/door/window outline and
keeping the largest enclosed region, so L-shaped plans, chamfered corners, and
recessed porches are not replaced by a bounding box.

Room polygons are kept faithful to the drawing; L-shaped living/dining spaces
are preserved instead of being rejected as low-solidity shapes. A conservative
12-degree orthogonal snap straightens hand-drawn edges while rejecting any
snap that would change a room's area by more than 20%.

### Wall and room handling

- Room seeds come from the model's wall network, doorway gaps, and the
  distance-transform cores of the free floor. Seeds grow through open floor and
  merge across wide contacts, which keeps a room with an open-plan alcove
  together while preserving real partitions.
- A wall component is reinforced only when it lies close to a detected room
  edge. This preserves the blueprint's alignment without turning dimension
  lines, stair treads, or furniture outlines into detached floating walls.
- Walls are built from room edges with a constant 13 cm interior thickness and
  an 18 cm exterior footprint band. They extend to the full storey height and
  are cut for real doors and windows. The base slab and removable ceiling follow
  the flood-filled footprint even when room extraction leaves fragments.
- Rooms down to 1.2 m² with a 0.7 m minimum dimension are kept. Furniture is
  skipped below 1.8 m², and compact furniture and slimmer door/window buffers
  are used in rooms under 8 m² so small real-world bedrooms still receive a
  correctly scaled bed.
- Noisy hand-drawn plans with many disconnected wall components use a more
  aggressive growth barrier that ignores thin furniture and annotation strokes.
  Clean structural plans keep the strict barrier, which avoids merging adjacent
  rooms through narrow walls.

## Viewer integration

- Nodes named `ceiling` are toggled by the viewer's Ceiling button.
- `__view_eye` / `__view_target` are hidden marker nodes used by the
  eye-level Interior preset. The eye is chosen from the living-room seating
  group, away from walls and the TV, so the shot frames the sofa and media
  wall instead of the back of the sofa.
- Floors use generated wood, plaster, tile, and marble textures; the GLB is
  fully self-contained and needs no external image assets.

## Setup

```bash
npm run setup:3d
```

This creates `.venv-3d/`, installs the CPU PyTorch stack, and downloads the
segmentation weights to `floorplan3d/weights/best.safetensors` (about 93 MB).
Both are git-ignored.

The server uses the venv automatically. Override the interpreter or weights
with:

```dotenv
FLOORPLAN3D_PYTHON=.venv-3d/Scripts/python.exe
FLOORPLAN3D_WEIGHTS=floorplan3d/weights/best.safetensors
```

## Running the converter directly

```bash
.venv-3d/Scripts/python.exe floorplan3d/infer.py \
  --image plan.png \
  --out plan.glb \
  --debug-dir .data/floorplan-debug
```

The script prints one JSON progress object per line on stdout. `--debug-dir`
also writes the 512x512 model input, the colour-coded mask, and the raw
polygons, which is the fastest way to diagnose an input the model does not
like.

## Provider selection

`ROMIFY_3D_PROVIDER` controls which engine the server uses:

| Value            | Uploaded floor plan            | Text prompt                    |
| ---------------- | ------------------------------ | ------------------------------ |
| `auto` (default) | Local engine                   | Meshy, if `MESHY_API_KEY` is set |
| `local`          | Local engine                   | Rejected with a clear message  |
| `meshy`          | Meshy image-to-3D              | Meshy text-to-3D               |

## Attribution

- Model architecture, CubiCasa5K training recipe, weights, and the polygon
  extraction approach: [Yytsi/floorplan-to-3d](https://github.com/Yytsi/floorplan-to-3d),
  MIT, copyright (c) 2026 Tuukka Yildirim. The license text is reproduced in
  [`LICENSE`](./LICENSE).
- Test plans and the four-class taxonomy come from the
  [CubiCasa5K dataset](https://github.com/CubiCasa/CubiCasa5k).

This folder is an adapter, not a fork: it replaces the upstream Cairo/SVG
input path with Pillow + OpenCV so ordinary raster uploads can be processed,
and adds trimesh GLB export for the app's viewer.

## Limits

- Designed for architectural line drawings viewed from above (CubiCasa-style
  plans). Perspective photos, hand sketches, and very stylised plans will be
  less accurate.
- Dense furniture symbols in hand-drawn plans can still split a room or leave
  a small unfurnished pocket. Clean structural plans produce the best results.
- Room names are inferred from size and adjacency, not read from the drawing.
  Small closets may be classified as compact bedrooms when no label is
  available.
- CPU inference and conversion take roughly 4-20 seconds on a modern laptop.
