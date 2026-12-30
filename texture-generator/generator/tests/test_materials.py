"""Material maps must describe the surface, not the brightness of the paint. No model, no network.

Conner Ward via Claude Code 2026

Run in generator/:  python -m pytest tests
"""

import io
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402

N = 1024


def to_png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def painted():
    """Light surface with a dark disc of paint, left of the middle."""
    y, x = np.mgrid[:N, :N]
    a = np.full((N, N, 3), 220, np.uint8)
    a[np.hypot(x - 256, y - 512) < 120] = 25
    return a


def bump():
    """OpenGL normals of one round bump right of the middle; the paint does not show it."""
    y, x = np.mgrid[:N, :N].astype(float)
    r2 = ((x - 768) ** 2 + (y - 512) ** 2) / 60**2
    h = 40 * np.exp(-r2)
    dx, dy = -2 * (x - 768) / 60**2 * h, -2 * (y - 512) / 60**2 * h
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def flat():
    n = np.zeros((N, N, 3))
    n[..., 2] = 1
    return n


def encode(n):
    return ((n + 1) * 127.5).round().astype(np.uint8)


def use_fal(monkeypatch, normal):
    """fal answers with these normals and, as it often does, a height that copies brightness."""
    monkeypatch.setattr(main, "backend", "fal")
    calls = []

    def run(endpoint, args, usd):
        calls.append(endpoint)
        if endpoint != main.fal_backend.ESTIMATE:
            return {"images": [{"url": "picture"}]}
        return {"images": [{"url": m, "map_type": m} for m in args["maps"]]}

    def download(url):
        gray = painted()[..., 0]
        a = {
            "picture": painted(), "basecolor": painted(), "normal": encode(normal),
            "roughness": np.full_like(gray, 90), "height": gray,
        }[url]
        pad = main.fal_backend.PAD
        return Image.fromarray(a) if url == "picture" else main.materials.pad_periodic(Image.fromarray(a), pad)

    monkeypatch.setattr(main.fal_backend, "_run", run)
    monkeypatch.setattr(main.fal_backend, "_download", download)
    return calls


def use_chord(monkeypatch, normal):
    torch = pytest.importorskip("torch")
    n = normal * [1, -1, 1]  # CHORD's green points down
    t = torch.from_numpy((n + 1) / 2).float().permute(2, 0, 1).unsqueeze(0)
    monkeypatch.setattr(main, "backend", "local")
    monkeypatch.setattr(main, "device", "cpu")
    monkeypatch.setattr(
        main, "chord_model", lambda x: {"normal": t, "roughness": torch.full((1, N, N), 90 / 255)}
    )


@pytest.fixture(params=[use_fal, use_chord])
def backend(request, monkeypatch):
    main._maps_cache.clear()
    return lambda normal: request.param(monkeypatch, normal)


def ask(path):
    r = TestClient(main.app).post(path, files={"image": ("t.png", to_png(painted()), "image/png")})
    assert r.status_code == 200, r.text
    return Image.open(io.BytesIO(r.content))


def test_dark_paint_on_a_flat_surface_is_not_a_hole(backend):
    backend(flat())
    height = np.asarray(ask("/displacement")).astype(float)
    assert np.ptp(height) / 65535 < 0.05
    normal = np.asarray(ask("/normal")).astype(float)
    assert np.abs(normal[..., :2] - 127.5).max() < 3


def test_maps_follow_the_surface(backend):
    backend(bump())
    height = np.asarray(ask("/displacement")).astype(float) / 65535
    assert height[512, 768] > height[512, 256] + 0.5  # the bump is up, the paint is not down
    assert abs(height[512, 256] - height[512, 256 - 200]) < 0.1
    normal = np.asarray(ask("/normal")).astype(float)
    assert normal[512, 768 + 40, 0] > 150 > 105 > normal[512, 768 - 40, 0]
    assert normal[512 - 40, 768, 1] > 150 > 105 > normal[512 + 40, 768, 1]  # +Y up
    assert np.abs(normal[512, 236:277, :2] - 127.5).max() < 12


def test_height_has_16_bit(backend):
    backend(bump())
    im = ask("/displacement")
    assert im.mode.startswith("I")
    assert len(np.unique(np.asarray(im))) > 1000


def test_roughness_is_the_estimate(backend):
    backend(bump())
    rough = np.asarray(ask("/roughness"))
    assert np.abs(rough.astype(float) - 90).max() <= 1


def test_generated_material_is_paid_for_once(monkeypatch):
    main._maps_cache.clear()
    calls = use_fal(monkeypatch, bump())
    client = TestClient(main.app)
    tile = client.post("/generate", data={"prompt": "x", "width": N, "height": N}).content
    for path in ("/displacement", "/normal", "/roughness"):
        assert client.post(path, files={"image": ("t.png", tile)}).status_code == 200
    assert calls == [main.fal_backend.PICTURE, main.fal_backend.ESTIMATE]


@pytest.mark.parametrize("size", [(256, 256), (384, 256)])
def test_tile_edges_meet(size):
    rng = np.random.default_rng(1)
    big = main.materials._blur(rng.normal(size=(800, 800, 3)), 6, mode="nearest")
    big = big + np.linspace(0, 0.1, 800)[None, :, None]  # opposite edges differ
    big = ((big - big.min()) / np.ptp(big) * 255).astype(np.uint8)
    t = np.asarray(main.materials.seamless_tile(Image.fromarray(big), *size)).astype(float)
    assert t.shape[:2] == size[::-1]
    for a in (t, np.swapaxes(t, 0, 1)):
        inside = np.abs(np.diff(a, axis=0)).mean()
        assert np.abs(a[0] - a[-1]).mean() < 1.6 * inside


def test_height_edges_meet():
    rng = np.random.default_rng(2)
    n = main.materials.normals(main.materials._blur(rng.normal(size=(256, 256)), 4) * 60)
    h = main.materials.integrate(n)
    assert np.abs(h[0] - h[-1]).mean() < 1.6 * np.abs(np.diff(h, axis=0)).mean()
    assert np.abs(h[:, 0] - h[:, -1]).mean() < 1.6 * np.abs(np.diff(h, axis=1)).mean()


def test_backend_choice(caplog):
    assert main.choose_backend({}) == "local"
    assert main.choose_backend({"FAL_KEY": "x"}) == "fal"
    assert main.choose_backend({"FAL_KEY": "x", "MATERIAL_BACKEND": "local"}) == "local"
    with caplog.at_level(logging.WARNING):
        assert main.choose_backend({"MATERIAL_BACKEND": "fal"}) == "local"
    assert "FAL_KEY is not set" in caplog.text
    with pytest.raises(ValueError, match="use 'local' or 'fal'"):
        main.choose_backend({"MATERIAL_BACKEND": "chord"})


def test_other_web_pages_cannot_spend(monkeypatch):
    use_fal(monkeypatch, bump())
    client = TestClient(main.app)
    assert client.get("/health", headers={"origin": "https://example.com"}).status_code == 403
    assert client.get("/health", headers={"origin": "http://localhost:5173"}).status_code == 200


def test_missing_chord_says_so(monkeypatch):
    main._maps_cache.clear()
    pytest.importorskip("torch")
    monkeypatch.setattr(main, "backend", "local")
    monkeypatch.setattr(main, "chord_model", None)
    monkeypatch.setattr(main, "chord_error", "CHORD could not be loaded: 401")
    r = TestClient(main.app).post("/normal", files={"image": ("t.png", to_png(painted()))})
    assert r.status_code == 503 and "401" in r.json()["detail"]
