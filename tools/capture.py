from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "viewer" / "dist" / "index.html"
MEDIA = ROOT / "docs" / "media"
HERO_VIEW = ([-1.9, -2.9, 4.15], [0.45, 0.1, 2.6])
ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
        "--enable-webgl"]
# Hardware WebGL through ANGLE/Metal; ~10x faster than SwiftShader for 4K supersampled frames.
GPU_ARGS = ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]
# sRGB frames -> bt709 limited-range YUV, tagged so browsers don't shift the colours.
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
TO_YUV = (
    "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
    "format=yuv420p"
)
USE_GPU = False


def _open(
    pw, width: int, height: int, fragment: str = "", scale: float = 1
) -> tuple[Page, list[str]]:
    browser = (pw.chromium.launch(channel="chromium", args=GPU_ARGS) if USE_GPU
               else pw.chromium.launch(args=ARGS))
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
    errors: list[str] = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(INDEX.as_uri() + fragment)
    page.wait_for_function("window.viewer !== undefined")
    return page, errors


def check() -> None:
    shots = MEDIA / "screens"
    shots.mkdir(parents=True, exist_ok=True)
    views = [("race", "orbit", 4.2), ("race", "chase", 4.2), ("race", "fpv", 3.0),
             ("hover", "orbit", 3.5), ("hover", "chase", 2.4), ("speed", "orbit", 9.0),
             ("speed", "chase", 6.2)]
    with sync_playwright() as pw:
        page, errors = _open(pw, 1440, 900)
        for scenario, camera, t in views:
            page.evaluate("([s, c]) => window.viewer.load(s, c)", [scenario, camera])
            for k in range(40):
                page.evaluate("([t, dt]) => window.viewer.frame(t, dt)",
                              [t - 0.02 * (39 - k), 0.02])
            path = shots / f"{scenario}_{camera}.png"
            page.screenshot(path=str(path))
            print(path)
        pixels = page.evaluate(
            "() => { const c = document.getElementById('scene');"
            " const g = document.createElement('canvas'); g.width = 64; g.height = 64;"
            " const x = g.getContext('2d'); x.drawImage(c, 0, 0, 64, 64);"
            " const d = x.getImageData(0, 0, 64, 64).data; let s = new Set();"
            " for (let i = 0; i < d.length; i += 4) s.add(d[i] >> 4 << 8 | d[i+1] >> 4 << 4"
            " | d[i+2] >> 4); return s.size; }")
        page.context.browser.close()
    if errors:
        sys.exit("console errors:\n" + "\n".join(errors))
    if pixels < 8:
        sys.exit(f"WebGL canvas looks blank ({pixels} distinct colours)")
    print(f"viewer OK: no console errors, canvas has {pixels} distinct colour buckets")


def _record(pw, out_dir: Path, scenario: str, camera: str, t0: float, t1: float, slow: float,
            fps: int, size: tuple[int, int], orbit: tuple[list, list] | None = None) -> None:
    page, errors = _open(pw, *size)
    page.evaluate("([s, c]) => window.viewer.load(s, c)", [scenario, camera])
    page.evaluate("() => window.viewer.ui('hud')")
    if orbit:
        page.evaluate("([p, t]) => window.viewer.orbit(p, t)", list(orbit))
    dt = slow / fps
    for _ in range(30):
        page.evaluate("([t, dt]) => window.viewer.frame(t, dt)", [t0, 1.0 / fps])
    n = int((t1 - t0) / dt)
    for k in range(n):
        page.evaluate("([t, dt]) => window.viewer.frame(t, dt)", [t0 + k * dt, dt])
        page.screenshot(path=str(out_dir / f"f{k:05d}.png"))
    page.context.browser.close()
    if errors:
        sys.exit("console errors:\n" + "\n".join(errors))


def _record_master(pw, master: Path, scenario: str, camera: str, t0: float, t1: float,
                   slow: float, fps: int, css: tuple[int, int], size: tuple[int, int],
                   orbit: tuple[list, list] | None = None) -> None:
    """Frame-step one clip at 2x the output resolution and pipe it, Lanczos-downscaled, into a
    lossless FFV1 master. The page is laid out at `css` so the HUD keeps its proportions."""
    supersample = 2 * size[0] / css[0]
    page, errors = _open(pw, *css, scale=supersample)
    page.evaluate("([s, c]) => window.viewer.load(s, c)", [scenario, camera])
    page.evaluate("() => window.viewer.ui('hud')")
    page.evaluate("(r) => window.viewer.setPixelRatio(r)", supersample)
    if orbit:
        page.evaluate("([p, t]) => window.viewer.orbit(p, t)", list(orbit))
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps),
         "-c:v", "png", "-i", "-", "-vf",
         f"scale={size[0]}:{size[1]}:flags=lanczos+accurate_rnd+full_chroma_int",
         "-c:v", "ffv1", "-pix_fmt", "bgr0", str(master)],
        stdin=subprocess.PIPE)
    dt = slow / fps
    for _ in range(30):
        page.evaluate("([t, dt]) => window.viewer.frame(t, dt)", [t0, 1.0 / fps])
    n = int((t1 - t0) / dt)
    for k in range(n):
        page.evaluate("([t, dt]) => window.viewer.frame(t, dt)", [t0 + k * dt, dt])
        pipe.stdin.write(page.screenshot(type="png"))
    page.context.browser.close()
    pipe.stdin.close()
    if pipe.wait() != 0:
        sys.exit("ffmpeg failed while writing the master")
    if errors:
        sys.exit("console errors:\n" + "\n".join(errors))


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def media() -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    fps = 25
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hero = tmp / "hero"
        hero.mkdir()
        _record(pw, hero, "hover", "orbit", 1.5, 6.3, 0.5, fps, (1000, 562), orbit=HERO_VIEW)
        palette = tmp / "palette.png"
        vf = "fps=20,scale=800:-1:flags=lanczos"
        _ffmpeg("-framerate", str(fps), "-i", str(hero / "f%05d.png"), "-vf",
                f"{vf},palettegen=max_colors=128:stats_mode=diff", str(palette))
        _ffmpeg("-framerate", str(fps), "-i", str(hero / "f%05d.png"), "-i", str(palette),
                "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                str(MEDIA / "hero.gif"))

        # Replay tour: 1080p60, rendered at 4K and downscaled, encoded once from a lossless master.
        tour_fps = 60
        clips = []
        tour = [("hover", "orbit", 1.4, 7.0, 0.5, HERO_VIEW),
                ("speed", "chase", 4.3, 12.0, 0.5, None),
                ("race", "chase", 0.5, 9.5, 0.5, None)]
        for i, (scenario, camera, t0, t1, slow, orbit) in enumerate(tour):
            clip = tmp / f"clip{i}.mkv"
            _record_master(pw, clip, scenario, camera, t0, t1, slow, tour_fps, (1280, 720),
                           (1920, 1080), orbit)
            clips.append(clip)
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{c}'\n" for c in clips))
        src = ["-f", "concat", "-safe", "0", "-i", str(listing), "-vf", TO_YUV]
        _ffmpeg(*src, "-c:v", "libx264", "-preset", "slow", "-tune", "animation", "-crf", "20",
                "-profile:v", "high", "-g", str(2 * tour_fps), *BT709, "-movflags", "+faststart",
                str(MEDIA / "replay.mp4"))
        # AV1 keeps thin grid lines at ~25% fewer bytes than H.264; libvpx VP9 smears them.
        _ffmpeg(*src, "-c:v", "libsvtav1", "-preset", "4", "-crf", "30", "-svtav1-params",
                "tune=0", "-g", str(2 * tour_fps), *BT709, str(MEDIA / "replay.webm"))
    for name in ("hero.gif", "replay.mp4", "replay.webm"):
        print(f"{MEDIA / name}  {(MEDIA / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")
    parser = argparse.ArgumentParser(
        description="Render the 3D viewer headlessly: smoke-check it, take screenshots, and record "
        "the README\nhero GIF and an MP4 from deterministically stepped frames.\n\n"
        "    uv run --group media python tools/capture.py check\n"
        "    uv run --group media python tools/capture.py media --gpu   # hardware WebGL\n"
    )
    parser.add_argument("command", choices=("check", "media"))
    parser.add_argument("--gpu", action="store_true", help="render with hardware WebGL (Metal)")
    cli = parser.parse_args()
    USE_GPU = cli.gpu
    {"check": check, "media": media}[cli.command]()
