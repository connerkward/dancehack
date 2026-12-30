"""Hosted material backend: picture from Nano Banana 2, maps from PATINA, both on fal.ai.

Conner Ward via Claude Code 2026

The key is read from FAL_KEY when a request is made. It is sent to queue.fal.run only and is
never logged or returned.
"""

import base64
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

import materials

logger = logging.getLogger(__name__)

QUEUE = "https://queue.fal.run/"
PICTURE = "fal-ai/nano-banana-2"
PICTURE_FROM_REFERENCE = "fal-ai/nano-banana-2/edit"
ESTIMATE = "fal-ai/patina"
PICTURE_USD = 0.12  # list price of one 2K picture
MAPS = ["basecolor", "normal", "roughness", "height"]
PAD = 64  # px of its own wrap around the tile while it is estimated
TIMEOUT_S = 300
ASPECTS = ["21:9", "16:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16"]

PROMPT = (
    "Orthographic material scan, camera looking exactly straight down like a flatbed scanner, "
    "no perspective, same scale everywhere. Subject: {prompt}, as one continuous surface that "
    "fills the whole picture. Every part is unique, no shape appears twice, no mirrored or "
    "repeated groups, evenly dense from edge to edge, no focal point, no border, no text. "
    "Clear relief with high and low parts of several sizes. Completely even shadowless light "
    "from all sides, no directional shadow, no gloss, no reflections, no highlights."
)
REFERENCE = " Take the material, its colours and its structure from the attached picture."


class FalError(RuntimeError):
    pass


def _request(url: str, body: dict | None = None) -> dict:
    if not url.startswith(QUEUE):
        raise FalError("fal answered with an unexpected address")
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": "Key " + os.environ["FAL_KEY"].strip(),
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise FalError(f"fal answered {e.code}: {_reason(e.read())}") from None
    except urllib.error.URLError as e:
        raise FalError(f"fal cannot be reached: {e.reason}") from None


def _reason(raw: bytes) -> str:
    """The message of an error answer, without the request that fal may echo in it."""
    try:
        detail = json.loads(raw).get("detail", "no reason given")
        if isinstance(detail, list):
            detail = "; ".join(str(d.get("msg", "")) for d in detail)
        return str(detail)[:300]
    except (ValueError, AttributeError):
        return "no reason given"


def _run(endpoint: str, args: dict, usd: float) -> dict:
    job = _request(QUEUE + endpoint, args)
    logger.info(f"fal {endpoint}: request {job['request_id']}, list price ${usd:.3f}")
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        status = _request(job["status_url"])["status"]
        if status not in ("IN_QUEUE", "IN_PROGRESS"):
            return _request(job["response_url"])
        if time.monotonic() > deadline:
            raise FalError(f"{endpoint} did not finish within {TIMEOUT_S} s")
        time.sleep(1.5)


def _data_uri(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(materials.png(image)).decode()


def _download(url: str) -> Image.Image:
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            image = Image.open(io.BytesIO(r.read()))
            image.load()
            return image
    except OSError as e:
        raise FalError(f"a fal result could not be downloaded: {e}") from None


def _aspect(width: int, height: int) -> str:
    def off(a):
        x, y = map(int, a.split(":"))
        return abs(np.log((x / y) / (width / height)))

    return min(ASPECTS, key=off)


def picture(prompt: str, width: int, height: int, reference: Image.Image | None) -> Image.Image:
    """A seamless tile of the generated picture."""
    args = {
        "prompt": PROMPT.format(prompt=prompt),
        "resolution": "2K",
        "aspect_ratio": _aspect(width, height),
        "output_format": "png",
    }
    endpoint = PICTURE
    if reference is not None:
        endpoint = PICTURE_FROM_REFERENCE
        args["prompt"] += REFERENCE
        args["image_urls"] = [_data_uri(reference)]
    out = _run(endpoint, args, PICTURE_USD)
    if not out.get("images"):
        raise FalError("fal returned no picture")
    return materials.seamless_tile(_download(out["images"][0]["url"]), width, height)


def estimate(tile: Image.Image) -> tuple[Image.Image, materials.Maps]:
    """Colour without light, and the maps, of a seamless tile."""
    w, h = tile.size
    padded = materials.pad_periodic(tile.convert("RGB"), PAD)
    usd = 0.01 + 0.01 * len(MAPS) * padded.width * padded.height / 1e6
    out = _run(
        ESTIMATE,
        {"image_url": _data_uri(padded), "maps": MAPS, "output_format": "png"},
        usd,
    )
    got = {}
    for m in out.get("images", []):
        im = _download(m["url"])
        # The answer may have another size than the question
        kx, ky = im.width / padded.width, im.height / padded.height
        box = (PAD * kx, PAD * ky, (PAD + w) * kx, (PAD + h) * ky)
        mode = "RGB" if m["map_type"] in ("basecolor", "normal") else "L"
        got[m["map_type"]] = im.convert(mode).resize((w, h), Image.BICUBIC, box=box)
    missing = set(MAPS) - set(got)
    if missing:
        raise FalError(f"PATINA returned no {', '.join(sorted(missing))} map")

    def unit(name):
        return np.asarray(got[name], dtype=np.float64) / 255

    relief, agreement = materials.fuse(unit("normal") * 2 - 1, unit("height"))
    source = "height + normals" if agreement >= materials.MIN_AGREEMENT else "normals only"
    logger.info(f"Relief from {source} (agreement {agreement:.2f})")
    return got["basecolor"], materials.Maps(
        height=materials.to_unit(relief),
        normal=materials.normals(relief),
        roughness=unit("roughness"),
    )
