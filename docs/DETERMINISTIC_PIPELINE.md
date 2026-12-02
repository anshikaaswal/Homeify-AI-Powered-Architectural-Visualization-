# Deterministic blueprint-to-3D pipeline

## Why the previous pipeline was replaced

The default reconstruction path was `floorplan3d/infer.py` (ResNet34-UNet,
CubiCasa5K weights). On the supplied real blueprints it was not a reliable
architecture reconstruction engine:

| Root cause | Observed effect |
| --- | --- |
| Every image was resized/letterboxed to 512×512 | Aspect ratio and printed dimensions were destroyed before scaling |
| Wall/room geometry came from heuristic contour cleanup | Jagged, fragmented or missing rooms; one failing plan produced only `living area=19.92` and `kitchen area=6.81`, missing the labelled bedroom and bathroom |
| Scale was effectively invented (a fixed ~12 m assumption) | Room areas and clear widths did not match the printed GFA/dimensions |
| Door gaps/swing evidence was extracted but not consumed by the mesh builder | Openings were missing or decorative rather than real wall cuts |
| Furniture, text and dimension lines were part of the same ink mask | Cabinets and labels were interpreted as walls/windows |
| No shared typed model existed between Python and the frontend | Detection and rendering were coupled through an opaque GLB |
| No geometry validation, debug artifacts, calibration or 2D correction loop | Bad output reached the renderer with no explanation or repair path |
| Viewer used a free orbit camera over a GLB | It could not guarantee an exact 90° architectural plan view |

The legacy files are preserved, but the default is now
`architectural_cv/convert.py` → `ArchitectureModel` JSON →
`ArchitecturalViewer`.

## Pipeline stages

`architectural_cv/pipeline.py` runs deterministic, independently timed stages:

1. **Upload/preprocess** — crop to the detected drawing region, remove page
   frame, text and decorations, retain long architectural ink strokes.
2. **OCR evidence** — offline `rapidocr_onnxruntime` extracts room labels,
   printed areas and dimensions. It is evidence only, never a generative model.
3. **Footprint/walls** — dominant-axis Hough evidence is filtered, merged into
   maximal collinear runs and snapped.
4. **Rooms** — wall barriers are closed at intersections, polygons are
   reconstructed, double-line wall slivers are absorbed, and OCR labels are
   assigned.
5. **Openings** — gaps along validated walls are classified by swing arcs and
   parallel glazing evidence. Furniture outlines are excluded first. Clean
   vector drawings that split a wall into stubs are handled by a symbol-gated
   collinear-stub fallback: a door leaf must stop at the swing radius, and a
   window's glazing strokes must start and end at the wall stubs.
6. **Scale** — printed areas/dimensions/GFA are reconciled. Manual metres-per-
   pixel, building width and wall height override automatic calibration.
7. **Geometry validation** — wall continuity, room polygon validity, opening
   attachment, scale sanity and furniture collisions are checked.
8. **Building rules** — preliminary checks report `PASS`/`FAIL` only when a
   verified local limit is configured; otherwise `NEEDS INFORMATION` or
   `UNABLE TO VERIFY`. No regulatory threshold is invented.
9. **3D geometry** — `components/three/ArchitecturalViewer.tsx` renders floors,
   cut walls, door/window fixtures and furniture from the JSON.
10. **Interaction** — fixed straight-down orthographic camera with pan, zoom,
    fit/reset, ceiling toggle and fullscreen; PNG snapshot export.
11. **Correction loop** — the 2D editor edits room labels/types and opening
    decisions; corrections are replayed by the Python engine and produce a new
    validated JSON model.

The JSON contract is `lib/architecture.ts`. Coordinates are metres:
`x=east`, `y=up`, `z=north`; blueprint image Y maps to world Z.

## Files changed or added

### Deterministic engine

- `architectural_cv/geometry.py`, `preprocess.py`, `ocr_text.py`, `walls.py`,
  `openings.py`, `rooms.py`, `scale.py`, `validate.py`, `compliance.py`,
  `furnish.py`, `pipeline.py`, `convert.py`
- `architectural_cv/rules/README.md`

### Server / contract

- `app/server/floorplan3d.server.ts` — default deterministic CLI job, manual
  options, correction replay, legacy opt-in
- `app/server/model-cache.server.ts` — public JSON and debug-image caching
- `app/server/jobs.server.ts` — architecture URLs and detection summary in jobs
- `app/server/generation.server.ts` — scale/correction input normalization
- `app/routes/api.generate.ts`, `app/routes/api.generation.$jobId.ts`
- `lib/architecture.ts`, `lib/ai.action.ts`, `type.d.ts`

### Frontend

- `components/three/ArchitecturalViewer.tsx`, `components/three/Furniture.tsx`,
  `components/three/localTextures.ts`
- `components/ArchitectureTools.tsx`
- `app/routes/visualizer.$id.tsx`, `app/app.css`
- `scripts/setup-floorplan3d.mjs`, `.env.example`, `README.md`

### Tests

- `tests/test_architectural_cv.py` — Python geometry/model tests, including
  synthetic 1/2/3 BHK drawings with split-wall openings
- `scripts/test-api.mjs` — running-server API, artifacts, export, save/delete
  (`npm run test:api` with the server on port 4173)
- `scripts/test-render-input.mjs` — renderer-input safety check
  (`npm run test:render -- path/to/architecture.json`)

Legacy `floorplan3d/infer.py`, `structure.py`, `interior.py`, Meshy routes and
GLB cache behavior remain intact.

## Windows setup and usage

From PowerShell in the project folder:

```powershell
py -3.10 -m pip --version   # or use python --version
npm install
npm run setup:3d
npm run dev
```

Open <http://localhost:5173>, sign up locally, create a project from an
uploaded top-down JPG/PNG, leave the prompt empty, and choose **Generate 3D**.
After the job finishes, use **Plan & scale**, **Validation & rules** and
**Debug** under the prompt bar. Change a scale or a room/opening decision and
choose **Apply & regenerate**.

For a production build:

```powershell
npm run typecheck
npm run build
npm start
```

To restore the old learned engine:

```powershell
npm run setup:3d -- --weights
# add ROMIFY_LEGACY_3D=1 to .env, then restart npm run dev
```

## Tests actually run

Executed on this Windows checkout with
`C:\Users\HP\OneDrive\Attachments\Romify\.venv-3d\Scripts\python.exe` and Node:

```text
python -m unittest discover -s tests -p "test_*.py" -v
Ran 5 tests in 38.855s
OK

python -m architectural_cv.convert --image ".data/local3d/91fcac86-77dc-43d6-8cf7-882b0245cdac/input.jpg" --out arch-final.json --debug-dir arch-final-debug
{"stage":"done","progress":100,"walls":41,"rooms":4,"doors":2,"windows":1}
validation.status=valid; errors=0; warnings=0; scale=ocr-area (0.02092842 m/px)

npm run test:render -- arch-final.json
[render-input] PASS: 41 walls, 4 rooms, 2 doors, 1 windows, 21 furniture items

npm run typecheck
 passed

npm run build
 passed (client + SSR bundles)

npm run test:api  (built server on 127.0.0.1:4173)
[e2e] ALL CHECKS PASSED
```

The Python suite covers the real failing blueprint, synthetic 1/2/3 BHK plans
with split-wall doors/windows, manual scale, room/opening correction replay and
the CLI. The API run covered config, upload, polling, structured JSON, room
correction replay, 10 debug images, JSON export, visualizer route and local
save/get/delete. No headless WebGL pixel comparison was executed; rendering
coverage is TypeScript/build success plus the renderer-input safety check.

Correction replay was also exercised directly: `op-1` was rejected into
uncertain openings, `op-2` was converted from window to door, IDs remained
unique, and manual room renaming changed `labelSource` to `manual`.

## Known limitations

- Works best on clean, top-down architectural drawings with solid wall lines.
  Perspective photos, heavy shading, rotated scans and very faint prints remain
  difficult.
- OCR must be legible to recover room names and printed areas. Missing OCR
  falls back to automatic dimension/estimated scale, which lowers confidence.
- Dominant horizontal/vertical wall axes are assumed. Truly curved walls are
  approximated by segments.
- Split-wall openings need visible door leaf/swing or double-glazing strokes.
  Ambiguous gaps between wall stubs are not invented as geometry; use the 2D
  editor when a symbol is missing.
- Multi-floor drawings are treated as one plan; separate floors must be uploaded
  separately.
- Manual correction is replay-based (regenerate from corrected detection data),
  not direct vertex dragging on the mesh.
- Compliance is preliminary and jurisdiction-dependent. Add verified limits to
  `architectural_cv/rules/local_rules.json` before treating any numeric result
  as meaningful.
- Project history remains browser-local (`localStorage`), as in the original
  app; clearing site data removes saved projects.
- The legacy ResNet path still requires PyTorch and ~93 MB weights, but it is
  opt-in and does not affect default uploads.
