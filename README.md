# dancehack

Texture-painting timeline for dancer motion. Take 3D paths captured from a dancer (e.g. wrist/hand sensor data), render them as tubes whose width follows velocity, and paint generated textures onto them along an NLE-style timeline.

![dancehack UI](docs/screenshot.png)

## Context

Built under interdisciplinary artist **[Merli Guerra](https://www.instagram.com/merliguerra/)**, whose practice spans choreography, video, and visual installation. dancehack is a custom tool for translating recorded dancer movement into texturable 3D geometry that can be re-animated and re-skinned for video work and installations — the dancer's path becomes a brushstroke; the timeline picks what it's painted with.

| Studio / performance reference |   |
|---|---|
| ![Merli Guerra studio 1](docs/media/merli-1.jpg) | ![Merli Guerra studio 2](docs/media/merli-2.jpg) |

## Pipeline

![dancehack pipeline](docs/pipeline.png)

```mermaid
flowchart LR
    A["1 · Capture<br/>Dancer<br/><i>wrist sensors / video track</i>"] --> B["2 · Shape<br/>Velocity-weighted tubes<br/><i>radius ∝ velocity</i>"]
    B --> C["3 · Author<br/>NLE timeline<br/><i>tagged segments +<br/>fade keyframes</i>"]
    C --> D["4 · Generate (albedo)<br/><b>SDXL Base 1.0 + IP-Adapter</b><br/>or <b>Nano Banana 2</b> (fal)<br/><i>tileable</i>"]
    D --> E["4b · PBR<br/><b>CHORD (Ubisoft La Forge)</b><br/>or <b>PATINA</b> (fal)<br/><i>normal · height · roughness</i>"]
    E --> F["5 · Output<br/>Textured 3D<br/><i>video / installation</i>"]
    C -. "edit → re-render" .-> D
```

1. **Capture.** A dancer's motion is recorded as 3D paths (`t, x, y, z, velocity`) — wrist/body sensors or video tracking.
2. **Shape.** Each path becomes a 3D tube; tube radius is driven by velocity, so the geometry already encodes the energy of the movement.
3. **Author.** Drop tagged segments on a familiar NLE-style timeline (think After Effects / Premiere) and shape the look over time with fade keyframes per track.
4. **Generate.** Each tag's texture is produced by a local Python service. By default it runs these models on your machine; with a fal.ai key it uses hosted ones instead, see [Material backends](#material-backends):
   - **Albedo / color:** [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) with **circular padding on the UNet + VAE** for seam-free horizontal tiling, conditioned by **[IP-Adapter for SDXL](https://huggingface.co/h94/IP-Adapter)** (`ip-adapter_sdxl.bin`) when a reference image is supplied alongside the text prompt.
   - **PBR maps:** **[CHORD](https://huggingface.co/Ubisoft/ubisoft-laforge-chord)** (Ubisoft La Forge) for neural material estimation — normal → height/displacement and roughness. **Research use only**, see [Licences](#licences).
5. **Output.** Textured tubes are rendered for video work, installation, or stage projection.

The authoring loop is fast: edit the timeline, hit Gen, swap a tag — the keyframe surface is the artist-facing affordance; the diffusion + PBR stack stays under the hood.

## What it does

- **3D viewport** — Each input path becomes a tube in 3D. Tube radius is driven by per-point velocity, so faster motion = thicker tube. Orbit/pan to inspect.
- **Timeline (NLE)** — One track per path. Drop tagged **segments** onto a track to assign a texture to a time range. Each segment shows a thumbnail of its tag's texture so the whole track reads as a strip.
- **Keyframe lane** — Below each segment row, a per-track curve of fade keyframes (0–1) drives displacement / opacity over time. Click to select, double-click to retag or add a lane.
- **Tag library** — Named tags (Fire, Leaf, Water, Lizard Skin, …) each carry a texture. The **Gen** button per tag runs, on the local backend, SDXL Base 1.0 + IP-Adapter (text prompt + optional reference image) with circular padding for a tileable albedo, then CHORD for normal + height + roughness maps. Diffusion progress is shown inline (e.g. `Step 0/30`).
- **Dancer video** — Drop a video file (or set a URL) into the top-left panel to scrub the dancer footage alongside the 3D scene and timeline.
- **Global controls** — `Tex ON/OFF`, `Disp` (displacement), `Density`, `Compress` sliders affect how textures are applied to the tubes.

## Input

The app consumes **path data**, not raw meshes: ordered 3D points with time (`{ t, x, y, z, velocity? }`). If you only have a mesh, you need a mesh→paths step first. See `texture-generator/HANDOFF.md §5`.

## Repo layout

```
dancehack/
├── texture-generator/      # The app (frontend + Python generator)
│   ├── frontend/           # React + Vite + TypeScript + react-three-fiber
│   ├── generator/          # FastAPI texture service, two material backends
│   ├── README.md           # Run instructions
│   └── HANDOFF.md          # Full architecture / data model / state of work
└── workflows/              # ComfyUI workflows: video → PLY, batch images → PLY
```

## Run

```bash
cd texture-generator/frontend
npm install
npm run dev
```

Open the dev URL printed by Vite (typically http://localhost:5173).

The **Gen** buttons need the generator on port 8100:

```bash
cd texture-generator/generator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or requirements-fal.txt, without torch
python main.py
```

## Material backends

One setting, `MATERIAL_BACKEND`, chooses where materials are made. If it is not set, the generator uses `fal` when `FAL_KEY` is set and `local` when it is not.

| | `local` | `fal` |
|---|---|---|
| Colour | SDXL Base 1.0 with circular padding, IP-Adapter for a reference image | Nano Banana 2 at 2K, cut to a seamless tile by `materials.py`, then PATINA's base colour (light taken out) |
| Normal, height, roughness | CHORD | PATINA. Height gives the broad form, normals the fine detail; if the two disagree, the height is dropped |
| Runs | on your machine, offline once the models are downloaded | on fal.ai; prompt, reference image and texture are sent there |
| List price per 1024 px material | none | about $0.18: $0.12 picture + $0.06 maps (December 2026) |
| Steps, guidance, reference strength | used | not used; a reference image is used if its strength is above 0 |
| Use of the results | **research only** (CHORD) | fal.ai's terms |

To use fal, set the key in the shell that starts the generator:

```bash
export FAL_KEY=...                     # from https://fal.ai/dashboard/keys
python main.py
MATERIAL_BACKEND=local python main.py  # keep the key, use the local models
```

The key is read from the environment only and is never sent to the browser. With `fal`, the generator listens on 127.0.0.1 and refuses requests from pages that are not on localhost. `MATERIAL_BACKEND=fal` without a key falls back to `local` and says so in the log.

The local backend needs two things from Hugging Face on first start: SDXL (about 7 GB) and CHORD. CHORD is gated: accept its terms on the [model page](https://huggingface.co/Ubisoft/ubisoft-laforge-chord) and run `huggingface-cli login`. Without it the generator still makes colour textures, and the map endpoints answer 503 with the reason.

### Maps

Each endpoint takes the texture as `image` and returns a PNG:

- `POST /displacement`: height, 16 bit gray, white = out
- `POST /normal`: OpenGL normals (+Y up)
- `POST /roughness`: 8 bit gray, white = rough

They come from a material model, not from the brightness of the texture. A model can still be wrong: dark brush marks on a plain plate came back as grooves in a test with PATINA. On line patterns the seam cut can leave a broken line. The browser shows the height with 8 bit; the 16 bit are in the file.

On the tube, a new material stands out by 5.5 % of the circumference, like the materials finished by hand for the film (4 to 7.5 %). The Depth slider changes only this; the normal map keeps its strength. Materials saved before this setting existed keep their old depth and look until they are generated again.

Hand work on single materials (tints, leaf cushions, set roughness values) is not part of the generator.

### Tests

```bash
cd texture-generator/generator
pip install pytest httpx
python -m pytest tests                 # no model, no network

cd ../frontend
npm test                               # Node 22.18 or newer
```

## Licences

**CHORD is for research only.** Its code (`texture-generator/generator/chord/`, `normal_to_height.py`) and weights are under the [Ubisoft Machine Learning License (Research-Only - Copyleft)](texture-generator/generator/chord/LICENSE): academic or research purposes only, commercial use strictly prohibited. Do not use the `local` backend's maps in paid work. SDXL Base 1.0 has its own licence (CreativeML Open RAIL++-M).

## Data model (short)

| Type | Shape |
|------|-------|
| Path | `{ id, name, points: PathPoint[] }` |
| PathPoint | `{ t, x, y, z, velocity? }` |
| Segment | `{ id, trackId, start, end, tagId }` |
| Tag | `{ id, label, textureId?, textureUrl? }` |
| Keyframe | `{ id, trackId, time, value }` (0–1) |

Full reference: [`texture-generator/HANDOFF.md`](texture-generator/HANDOFF.md).
