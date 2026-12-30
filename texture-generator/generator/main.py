"""
Texture Generator Service v4.0

High-quality tileable texture generation using SDXL Base 1.0 (~7GB).
Seamless tiling via circular padding on all Conv2d layers (torus topology).
CHORD (Ubisoft La Forge) for PBR material estimation including height maps.
With FAL_KEY set, pictures and maps come from fal.ai instead (see fal_backend.py).
MATERIAL_BACKEND=local or fal chooses one of the two; no torch is needed for fal.

Features:
- Circular padding on both UNet + VAE for guaranteed seamless tiling
- Material-aware prompt engineering
- CHORD neural PBR estimation for displacement/height maps
- Normal, height (16 bit) and roughness endpoints, all from estimated maps
- IP-Adapter for reference image support
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from PIL import Image

import fal_backend
import materials

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Texture Generator", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipe = None
device = None
gen_lock = threading.Lock()
chord_model = None
chord_error = None

# ── Material backend ───────────────────────────────────────────────────────


def choose_backend(env=os.environ) -> str:
    """MATERIAL_BACKEND = local (SDXL + CHORD) or fal; unset = fal if there is a FAL_KEY."""
    wanted = env.get("MATERIAL_BACKEND", "").strip().lower()
    has_key = bool(env.get("FAL_KEY", "").strip())
    if wanted not in ("", "local", "fal"):
        raise ValueError(f"MATERIAL_BACKEND is '{wanted}'; use 'local' or 'fal'")
    if wanted == "fal" and not has_key:
        logger.warning(
            "MATERIAL_BACKEND is 'fal' but FAL_KEY is not set: "
            "using the local backend (SDXL + CHORD) instead"
        )
        return "local"
    return wanted or ("fal" if has_key else "local")


backend = choose_backend()


@app.middleware("http")
async def only_local_pages(request: Request, call_next):
    """With a paid backend, a web page from elsewhere must not spend the user's money."""
    origin = request.headers.get("origin")
    if backend == "fal" and origin:
        if not re.fullmatch(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?", origin):
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
    return await call_next(request)

# ── Material-aware prompt enhancement ──────────────────────────────────────

MATERIAL_HINTS = {
    "wood": "natural wood grain, timber surface, annual rings",
    "metal": "metallic surface, brushed metal finish, alloy",
    "stone": "natural stone surface, geological detail, mineral",
    "brick": "brickwork, mortar joints, clay brick masonry",
    "fabric": "woven textile, fabric weave pattern, thread detail",
    "water": "water surface, ripples, aquatic caustics, reflections",
    "fire": "flames, ember glow, combustion, heat distortion",
    "concrete": "poured concrete, cement surface, aggregate",
    "sand": "granular sandy surface, beach sand, fine particles",
    "leather": "leather surface, tanned hide, pores and creases",
    "marble": "marble surface, veined stone, polished mineral",
    "grass": "grass blades, lawn surface, green vegetation",
    "ice": "frozen ice surface, crystalline frost, frozen",
    "rust": "corroded metal, oxidized iron, rust patina, decay",
    "lava": "molten lava, volcanic surface, magma flow, incandescent",
    "moss": "moss-covered surface, bryophyte, green growth",
    "bark": "tree bark, wooden trunk, cortex texture, rough surface",
    "scales": "scaled surface, reptilian, overlapping scales",
    "crystal": "crystalline formation, faceted mineral, prismatic",
    "fur": "animal fur, hair strands, soft pelage",
    "rock": "rock face, geological formation, rough mineral",
    "tile": "ceramic tile surface, glazed finish, grout lines",
    "paint": "painted surface, brush strokes, pigment layers",
    "cloth": "woven cloth, textile weave, draped fabric fibers",
    "dirt": "soil surface, earth ground, terrain, organic matter",
    "mud": "wet mud surface, clay earth, viscous",
    "snow": "snow surface, powder snow, frozen crystals",
    "cloud": "cloud formation, atmospheric, volumetric vapor",
    "smoke": "smoke wisps, vapor trails, billowing",
    "energy": "energy field, plasma, electrical discharge",
    "circuit": "circuit board, electronic traces, PCB, chips",
    "neon": "neon glow, luminescent, fluorescent emission",
    "galaxy": "galactic nebula, cosmic gas, stellar dust",
    "abstract": "abstract pattern, geometric forms, procedural",
    "glass": "glass surface, refractive, translucent, smooth",
    "coral": "coral reef surface, marine organism, porous",
    "bone": "bone surface, osseous tissue, calcified",
    "chain": "chainmail, interlocking metal rings, armor",
    "hex": "hexagonal pattern, honeycomb, tessellation",
    "wave": "wave pattern, undulating surface, rhythmic",
    "fractal": "fractal pattern, recursive detail, self-similar",
    "slime": "viscous slime, glossy organic, translucent goo",
}


def enhance_prompt(prompt: str) -> tuple[str, str]:
    """Build SDXL-optimized prompt pair with material-type awareness."""
    prompt_lower = prompt.lower()
    hints = [hint for key, hint in MATERIAL_HINTS.items() if key in prompt_lower]
    hint_str = f", {', '.join(hints)}" if hints else ""

    enhanced = (
        f"close-up overhead photograph of {prompt} surface{hint_str}, "
        "top-down orthographic view, even flat lighting, "
        "highly detailed, sharp focus, 8k, "
        "no focal point, no center composition, "
        "random natural variation, irregular distribution, "
        "fills entire frame edge to edge uniformly"
    )

    negative = (
        "blurry, soft focus, low quality, low resolution, watermark, text, logo, "
        "border, frame, vignette, perspective distortion, vanishing point, "
        "3d render, depth of field, bokeh, "
        "human, person, face, fingers, animal, "
        "noisy, jpeg artifacts, compression artifacts, color banding, "
        "visible seam, uneven lighting, spotlight, gradient, "
        "obvious pattern, grid, symmetrical, repeating motif, centered object"
    )

    return enhanced, negative


# ── Circular padding for seamless tiling ───────────────────────────────────


def patch_conv2d_circular(module) -> int:
    """Patch all Conv2d layers to use circular padding for seamless tiling.

    Forces the diffusion process to operate on a torus topology,
    guaranteeing that opposite edges of the generated image are continuous.
    Applied to both UNet and VAE for full coverage.
    """
    import torch.nn as nn

    count = 0
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and m.padding != (0, 0):
            m.padding_mode = "circular"
            count += 1
    return count


# ── Pipeline loading ───────────────────────────────────────────────────────


def load_pipeline():
    """Load SDXL Base 1.0 with circular padding on UNet + VAE."""
    global pipe, device

    import torch
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        # MPS + float16 produces NaN in SDXL; use float32 for stability
        dtype = torch.float32
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    logger.info(f"Using device: {device}, dtype: {dtype}")

    logger.info("Loading SDXL Base 1.0 (~7GB fp16, ~14GB fp32)...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        use_safetensors=True,
    )

    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
    )

    # Circular padding for seamless tiling on both UNet and VAE
    logger.info("Patching Conv2d layers for circular padding...")
    unet_count = patch_conv2d_circular(pipe.unet)
    vae_count = patch_conv2d_circular(pipe.vae)
    logger.info(f"Patched {unet_count} UNet + {vae_count} VAE Conv2d layers")

    # Load IP-Adapter for reference image support
    # Note: enable_attention_slicing() is incompatible with IP-Adapter
    # (overwrites IP-Adapter attention processors), so we skip it.
    logger.info("Loading IP-Adapter for SDXL...")
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter_sdxl.bin",
    )
    pipe.set_ip_adapter_scale(0.0)
    logger.info("IP-Adapter loaded (default scale 0.0)")

    pipe.to(device)
    logger.info("Pipeline ready (SDXL Base + circular padding + IP-Adapter)")


def load_chord():
    """Load CHORD model for PBR material estimation (normal → height maps)."""
    global chord_model

    from omegaconf import OmegaConf
    from huggingface_hub import hf_hub_download
    from chord import ChordModel
    from chord.io import load_torch_file

    logger.info("Loading CHORD model for PBR estimation...")
    config_path = os.path.join(os.path.dirname(__file__), "config", "chord.yaml")
    config = OmegaConf.load(config_path)
    model = ChordModel(config)

    ckpt_path = hf_hub_download(
        repo_id="Ubisoft/ubisoft-laforge-chord",
        filename="chord_v1.safetensors",
    )
    logger.info(f"Loading CHORD weights from: {ckpt_path}")
    state_dict = load_torch_file(ckpt_path)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    # As in Ubisoft's own ComfyUI node, so that the maps tile like the texture
    patch_conv2d_circular(model)
    chord_model = model
    logger.info("CHORD model ready")


@app.on_event("startup")
async def startup():
    global chord_error
    if backend == "fal":
        logger.info("Material backend: fal.ai (paid, about $0.18 per 1024 px material)")
        return
    logger.info("Material backend: local (SDXL + CHORD)")
    load_pipeline()
    try:
        load_chord()
    except Exception as e:
        chord_error = f"CHORD could not be loaded, so there are no material maps: {e}"
        logger.error(chord_error)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "4.0.0",
        "backend": "fal" if backend == "fal" else "sdxl-base-1.0",
        "device": str(device) if device else "not loaded",
    }


# ── Texture generation ─────────────────────────────────────────────────────


def generate_fal(prompt, width, height, reference=None, on_step=lambda n: None) -> bytes:
    """Seamless colour tile as PNG; its maps are kept for the map endpoints."""
    on_step(0)
    tile = fal_backend.picture(prompt, width, height, reference)
    on_step(1)
    color, maps = fal_backend.estimate(tile)
    on_step(2)
    data = materials.png(color)
    remember_maps(data, maps)
    return data


@app.post("/generate")
async def generate(
    prompt: str = Form(...),
    width: int = Form(1024),
    height: int = Form(1024),
    steps: int = Form(30),
    guidance: float = Form(7.0),
):
    """
    Generate a tileable texture from a text prompt.

    - **prompt**: Text description (e.g. "red brick wall", "fire")
    - **width**: Output width, default 1024 (SDXL native), min 512, max 2048
    - **height**: Output height, default 1024
    - **steps**: Inference steps, default 30 (quality range: 20-50)
    - **guidance**: CFG scale, default 7.0 (range 5-12, higher = more prompt-faithful)
    """
    width = max(512, min(2048, (width // 8) * 8))
    height = max(512, min(2048, (height // 8) * 8))
    steps = max(10, min(50, steps))
    guidance = max(1.0, min(15.0, guidance))

    if backend == "fal":
        try:
            data = await run_in_threadpool(generate_fal, prompt, width, height)
        except fal_backend.FalError as e:
            raise HTTPException(502, str(e))
        return Response(data, media_type="image/png")

    import torch

    enhanced_prompt, negative_prompt = enhance_prompt(prompt)
    generator = torch.Generator(device="cpu")

    logger.info(
        f"Generating: '{prompt}' at {width}x{height}, steps={steps}, cfg={guidance}"
    )

    pipe.set_ip_adapter_scale(0.0)
    result = pipe(
        prompt=enhanced_prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        ip_adapter_image=Image.new("RGB", (224, 224), (0, 0, 0)),
    )

    image = result.images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@app.post("/generate-stream")
async def generate_stream(
    prompt: str = Form(...),
    width: int = Form(1024),
    height: int = Form(1024),
    steps: int = Form(30),
    guidance: float = Form(7.0),
    ip_adapter_scale: float = Form(0.0),
    reference_image: UploadFile | None = File(None),
):
    """Generate a tileable texture with SSE progress updates.

    Streams events:
      event: progress  data: {"step": N, "total": M}
      event: complete  data: {"image": "<base64 png>"}
      event: error     data: {"message": "..."}

    Optional IP-Adapter reference image:
      - reference_image: uploaded image file
      - ip_adapter_scale: strength 0-1 (0 = text only, 1 = image only)

    The fal backend has no steps, guidance or strength: it reports two steps (picture,
    maps) and uses the reference image if its strength is above 0.
    """
    width = max(512, min(2048, (width // 8) * 8))
    height = max(512, min(2048, (height // 8) * 8))
    steps = max(10, min(50, steps))
    guidance = max(1.0, min(15.0, guidance))
    ip_adapter_scale = max(0.0, min(1.0, ip_adapter_scale))

    # Read reference image before thread (UploadFile is async)
    ref_pil = None
    if reference_image is not None:
        try:
            ref_bytes = await reference_image.read()
            if ref_bytes:
                ref_pil = Image.open(io.BytesIO(ref_bytes)).convert("RGB")
                logger.info(
                    f"Reference image loaded: {ref_pil.size}, "
                    f"ip_adapter_scale={ip_adapter_scale}"
                )
        except Exception as e:
            logger.warning(f"Failed to read reference image: {e}")

    progress = {"step": 0, "total": 2 if backend == "fal" else steps}
    image_holder: list = [None]
    error_holder: list = [None]
    done = threading.Event()
    cancelled = threading.Event()

    def run_fal():
        def on_step(n):
            if cancelled.is_set():
                raise fal_backend.FalError("cancelled")
            progress["step"] = n

        try:
            ref = ref_pil if ip_adapter_scale > 0 else None
            image_holder[0] = generate_fal(prompt, width, height, ref, on_step)
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            error_holder[0] = str(e)
        finally:
            done.set()

    def run():
        try:
            import torch

            def on_step(p, step_index, timestep, cb_kwargs):
                progress["step"] = step_index + 1
                return cb_kwargs

            enhanced_prompt, negative_prompt = enhance_prompt(prompt)
            generator = torch.Generator(device="cpu")

            logger.info(
                f"Generating (stream): '{prompt}' at {width}x{height}, "
                f"steps={steps}, cfg={guidance}"
            )

            with gen_lock:
                # Set IP-Adapter scale (0.0 if no reference image)
                scale = ip_adapter_scale if ref_pil is not None else 0.0
                pipe.set_ip_adapter_scale(scale)

                # IP-Adapter requires ip_adapter_image always once loaded;
                # use a blank image when no reference is provided
                ip_image = ref_pil if ref_pil is not None else Image.new("RGB", (224, 224), (0, 0, 0))

                kwargs = dict(
                    prompt=enhanced_prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                    callback_on_step_end=on_step,
                    ip_adapter_image=ip_image,
                )

                result = pipe(**kwargs)

                # Reset scale to 0 after generation
                pipe.set_ip_adapter_scale(0.0)

            image_holder[0] = materials.png(result.images[0])
        except Exception as e:
            import traceback
            logger.error(f"Generation failed: {e}\n{traceback.format_exc()}")
            error_holder[0] = str(e)
        finally:
            done.set()

    thread = threading.Thread(target=run_fal if backend == "fal" else run)
    thread.start()

    async def events():
        last_step = -1
        try:
            while not done.is_set():
                if progress["step"] != last_step:
                    last_step = progress["step"]
                    yield f"event: progress\ndata: {json.dumps(progress)}\n\n"
                await asyncio.sleep(0.2)
        finally:
            # Set when the client has gone: do not pay for the maps of a cancelled picture
            if not done.is_set():
                cancelled.set()

        # Emit final progress
        if progress["step"] != last_step:
            yield f"event: progress\ndata: {json.dumps(progress)}\n\n"

        if error_holder[0]:
            yield f"event: error\ndata: {json.dumps({'message': error_holder[0]})}\n\n"
        else:
            b64 = base64.b64encode(image_holder[0]).decode()
            yield f"event: complete\ndata: {json.dumps({'image': b64})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── PBR map generation ─────────────────────────────────────────────────────


# The client asks for the maps of one texture one after the other; estimate them once.
_maps_cache: OrderedDict[str, materials.Maps] = OrderedDict()
_maps_lock = threading.Lock()


def remember_maps(image_bytes: bytes, maps: materials.Maps) -> None:
    _maps_cache[hashlib.sha256(image_bytes).hexdigest()] = maps
    while len(_maps_cache) > 4:
        _maps_cache.popitem(last=False)


def chord_maps(img: Image.Image) -> materials.Maps:
    """Normal and roughness from CHORD, height by Ubisoft's integration of the normal."""
    import torch
    from normal_to_height import normal_to_height

    if chord_model is None:
        raise HTTPException(503, chord_error or "CHORD is not loaded")

    # CHORD's native resolution
    x = np.asarray(materials.resize_periodic(img, 1024, 1024), dtype=np.float32) / 255
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    logger.info("Running CHORD material estimation...")
    with torch.no_grad():
        output = chord_model(x)
    encoded = output["normal"].cpu().float()  # [1, 3, 1024, 1024]
    rough = output["roughness"].cpu().float().reshape(1024, 1024).numpy()
    height = normal_to_height(encoded, subdivisions=8).numpy().astype(np.float64)

    n = encoded[0].permute(1, 2, 0).numpy().astype(np.float64) * 2 - 1
    n[..., 1] *= -1  # CHORD's green points down the picture; three.js expects up
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    # The integration always fills 0..1; a flat surface has to stay flat
    relief = np.ptp(materials.integrate(n)) / (materials.MIN_RELIEF * 1024)
    height = 0.5 + (height - 0.5) * min(1.0, relief)

    def fit(a):
        im = Image.fromarray(a.astype(np.float32))
        return np.asarray(materials.resize_periodic(im, *img.size), dtype=np.float64)

    n = np.stack([fit(n[..., i]) for i in range(3)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return materials.Maps(height=fit(height), normal=n, roughness=fit(rough))


def maps_of(upload: UploadFile) -> materials.Maps:
    data = upload.file.read()
    key = hashlib.sha256(data).hexdigest()
    with _maps_lock:
        if key not in _maps_cache:
            try:
                img = Image.open(io.BytesIO(data)).convert("RGB")
            except OSError:
                raise HTTPException(400, "not a readable image")
            try:
                maps = fal_backend.estimate(img)[1] if backend == "fal" else chord_maps(img)
            except fal_backend.FalError as e:
                raise HTTPException(502, str(e))
            remember_maps(data, maps)
        return _maps_cache[key]


@app.post("/displacement")
def displacement(image: UploadFile = File(...)):
    """Height of a color texture as a 16-bit gray PNG: white = out, middle gray = no offset."""
    return Response(materials.png_gray16(maps_of(image).height), media_type="image/png")


@app.post("/normal")
def normal_map(image: UploadFile = File(...), strength: float = Form(1.0)):
    """
    Tangent-space normal map (OpenGL, +Y up) of a color texture.

    - **strength**: factor on the slopes (default 1.0 = as estimated, range 0.1-10)
    """
    strength = max(0.1, min(10.0, strength))
    n = materials.scale_slopes(maps_of(image).normal, strength)
    return Response(materials.png_normal(n), media_type="image/png")


@app.post("/roughness")
def roughness(image: UploadFile = File(...)):
    """Roughness of a color texture as an 8-bit gray PNG: white = rough."""
    return Response(materials.png_gray8(maps_of(image).roughness), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    # A server that spends money listens on this machine only
    uvicorn.run(app, host="127.0.0.1" if backend == "fal" else "0.0.0.0", port=8100)
