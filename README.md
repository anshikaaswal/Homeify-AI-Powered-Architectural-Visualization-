

## Features

- 🚀 Server-side rendering
- ⚡️ Hot Module Replacement (HMR)
- 📦 Asset bundling and optimization
- 🔄 Data loading and mutations
- 🔒 TypeScript by default
- 🎉 TailwindCSS for styling
- 👤 Browser-local sign up / sign in with validated forms and persisted sessions
- 📖 [React Router docs](https://reactrouter.com/)

## Getting Started

### Installation

Install the dependencies:

```bash
npm install
```

### Development

Start the development server with HMR:

```bash
npm run dev
```

Your application will be available at `http://localhost:5173`.

### Accounts

Use the **Sign up** link in the navigation to create a local account, or **Log in**
to return to one. Accounts and sessions are stored in the browser (passwords are
salted and hashed with Web Crypto); there is no server-side identity provider.
Clearing site data removes accounts, sessions, and projects together. Uncheck
"Keep me signed in" to use a tab-only session instead.

## Building for Production

Create a production build:

```bash
npm run build
```

## Deployment

### Docker Deployment

To build and run using Docker:

```bash
docker build -t my-app .

# Run the container
docker run -p 3000:3000 my-app
```

The containerized application can be deployed to any platform that supports Docker, including:

- AWS ECS
- Google Cloud Run
- Azure Container Apps
- Digital Ocean App Platform
- Fly.io
- Railway

### DIY Deployment

If you're familiar with deploying Node applications, the built-in app server is production-ready.

Make sure to deploy the output of `npm run build`

```
├── package.json
├── package-lock.json (or pnpm-lock.yaml, or bun.lockb)
├── build/
│   ├── client/    # Static assets
│   └── server/    # Server-side code
```

## Styling

This template comes with [Tailwind CSS](https://tailwindcss.com/) already configured for a simple default starting experience. You can use whatever CSS framework you prefer.

## 3D generation

Uploaded floor plans use a **deterministic local OpenCV pipeline** by default.
It produces a validated `ArchitectureModel` JSON document; React Three Fiber
renders walls, rooms, doors, windows, floors and furniture directly from that
document in a fixed straight-down orthographic view. No API key, Blender,
Puter.js, or hosted reconstruction service is required. Text prompts still use
[Meshy](https://www.meshy.ai/) when an API key is configured.

### Deterministic floor-plan engine (no API key)

1. Install Python 3.10+.
2. Run `npm run setup:3d`. This creates `.venv-3d/` with OpenCV, NumPy,
   Shapely and offline OCR. Legacy ML weights are not downloaded by default.
3. Run `npm run dev` and upload a top-down floor plan.

The visualizer includes a **Plan & scale** panel for manual scale calibration,
room-name/type corrections, and accept/remove decisions for doors and windows.
**Validation & rules** shows geometry checks and preliminary building-rule
status; **Debug** exposes each pipeline stage and its overlay images. JSON and
PNG exports remain available from the project header.

See [`docs/DETERMINISTIC_PIPELINE.md`](docs/DETERMINISTIC_PIPELINE.md) for the
architecture, root-cause analysis, test commands, Windows setup and known
limitations.

See [`docs/BLUEPRINT_FORMAT.md`](docs/BLUEPRINT_FORMAT.md) for the drawing
format the engine expects. Six verified reference plans live in
[`public/blueprint-templates/`](public/blueprint-templates/):

| Plan | Reconstructs as |
| --- | --- |
| [Studio](public/blueprint-templates/studio.png) | 4 rooms · 4 doors · 3 windows |
| [1 BHK](public/blueprint-templates/1bhk.png) | 6 rooms · 6 doors · 7 windows |
| [2 BHK](public/blueprint-templates/2bhk.png) | 7 rooms · 7 doors · 7 windows |
| [3 BHK](public/blueprint-templates/3bhk.png) | 8 rooms · 8 doors · 6 windows |
| [Row house](public/blueprint-templates/rowhouse.png) | 7 rooms · 8 doors · 8 windows |
| [Office](public/blueprint-templates/office.png) | 8 rooms · 8 doors · 7 windows |
| [Overview](public/blueprint-templates/overview.png) | all six on one sheet |

The legacy 3 BHK reference remains at
[`public/blueprint-template.png`](public/blueprint-template.png) (10 walls,
8 rooms, 8 doors, 6 windows). Regenerate the set with
`npm run template:blueprint` and verify it with
`.venv-3d\Scripts\python.exe scripts/verify_blueprint_templates.py`.

### Preserved legacy engine

The original ResNet34-UNet/CubiCasa5K GLB path is kept for old projects and
comparison. Install it with `npm run setup:3d -- --weights`, then set
`ROMIFY_LEGACY_3D=1` in `.env` and restart. It is no longer the default because
its letterboxed segmentation and heuristic wall reconstruction produced
unreliable rooms and invented scale.

`ROMIFY_3D_PROVIDER` controls provider selection:

- `auto` (default): uploaded plans use the local engine; text prompts use
  Meshy if `MESHY_API_KEY` is set.
- `local`: only the local engine (requires an uploaded plan).
- `meshy`: all generations use Meshy.

### Meshy text-to-3D (optional)

1. Create an API key at <https://www.meshy.ai/developers>.
2. Set `MESHY_API_KEY` in `.env` (see `.env.example`).
3. Restart the dev server.

Meshy tasks consume credits, and some Meshy plans cannot create API tasks; the
UI surfaces provider errors (invalid key, credits, rate limits, moderation)
instead of returning a mock model. Text-only generation is disabled with a
clear notice when no key is configured; image-to-3D still works locally.

Generated GLB files and job metadata are cached in `.data/` on the app server
so models remain available after provider download URLs expire. That directory
is ignored by git and Docker. Project history is still stored in the browser's
`localStorage` and stays device-specific.

---

Built with ❤️ using React Router.
