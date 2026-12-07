"""Bounded video-to-image sampling for the existing vision encoder (no audio analysis).

This is sampled-frame understanding, not the model's native temporal video encoder.
Only uploaded data URLs and HTTP(S) sources are accepted; ffmpeg never receives a URL.
"""
import base64
import binascii
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

MAX_BYTES = 32 * 1024 * 1024
MAX_SECONDS = 120
MAX_FRAMES = 16


def _read_video(src):
    if not isinstance(src, str):
        raise ValueError("video_url must contain a URL string")
    if src.startswith("data:video/") and ";base64," in src:
        data = src.split(",", 1)[1]
        if len(data) > (MAX_BYTES + 2) // 3 * 4:
            raise ValueError("video exceeds 32 MiB")
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error) as ex:
            raise ValueError("invalid video base64") from ex
    elif src.startswith(("https://", "http://")):
        with urllib.request.urlopen(src, timeout=20) as response:
            raw = response.read(MAX_BYTES + 1)
    else:
        raise ValueError("video requires a data:video/...;base64 URL or HTTP(S) URL")
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("video is empty or exceeds 32 MiB")
    return raw


def video_parts(part):
    """video_url -> timestamped image parts, at most 16 frames from <=120 seconds."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise ValueError("video input requires ffmpeg and ffprobe in the server runtime")
    value = part.get("video_url")
    src = value.get("url") if isinstance(value, dict) else value
    count = part.get("max_frames", 8)
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= MAX_FRAMES:
        raise ValueError("video max_frames must be an integer from 1 to 16")
    raw = _read_video(src)
    try:
        with tempfile.TemporaryDirectory(prefix="qe-video-") as folder:
            path = Path(folder) / "input.video"
            path.write_bytes(raw)
            common = ["-v", "error", "-protocol_whitelist", "file,pipe"]
            info = subprocess.run(["ffprobe", *common, "-select_streams", "v:0", "-show_entries",
                                   "format=duration:stream=duration,codec_type", "-of", "json", str(path)],
                                  capture_output=True, timeout=15, check=True)
            meta = json.loads(info.stdout)
            if not meta.get("streams"):
                raise ValueError("video has no video stream")
            duration = float(meta.get("format", {}).get("duration") or meta["streams"][0].get("duration") or 0)
            if not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS:
                raise ValueError("video duration must be known and at most 120 seconds")
            out = [{"type": "text", "text": f"[Video: {duration:.3f}s; {count} uniformly sampled frames. "
                    "Only these frames are analysed; no audio or continuous motion analysis.]"}]
            subprocess.run(["ffmpeg", *common, "-nostdin", "-threads", "1", "-i", str(path),
                            "-map", "0:v:0", "-vf", f"fps={count / duration}:start_time=0:round=near,"
                            "scale=640:640:force_original_aspect_ratio=decrease", "-frames:v", str(count),
                            "-threads", "1", str(Path(folder) / "frame-%03d.png")],
                           capture_output=True, timeout=30, check=True)
            frames = sorted(Path(folder).glob("frame-*.png"))
            if len(frames) != count:
                raise ValueError("cannot decode the requested video frame sample")
            for i, frame in enumerate(frames):
                stamp = duration * i / count
                out.extend([{"type": "text", "text": f"[Video sample near {stamp:.3f}s]"},
                            {"type": "image", "_src": "data:image/png;base64," +
                             base64.b64encode(frame.read_bytes()).decode("ascii")}])
            return out
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as ex:
        raise ValueError("video could not be decoded within the runtime limits") from ex
