"""Frame recorder + ffmpeg encoder for ``e2e/capture.py`` video capture.

Grabs ``window.grabWindow()`` on a fixed-rate QTimer while the capture script
navigates, then encodes the PNG sequence to MP4 (H.264) and GIF via ffmpeg.
GIF is kept as the README-embeddable format; MP4 is the higher-quality
artifact. Both are skipped with a warning when ffmpeg is not on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import QTimer


class FrameRecorder:
    """Periodic offscreen frame grab into a temp dir, then ffmpeg encode."""

    def __init__(self, window, fps: int = 10) -> None:
        if fps < 1:
            raise ValueError("fps must be a positive integer")
        self._dir = Path(tempfile.mkdtemp(prefix="obrian-e2e-frames-"))
        self._idx = 0
        self.fps = fps
        self.timer = QTimer()
        self.timer.setInterval(max(1, round(1000 / fps)))
        self.timer.timeout.connect(self._grab)
        self._window = window
        self.timer.start()

    def _grab(self) -> None:
        img = self._window.grabWindow()
        img.save(str(self._dir / f"frame_{self._idx:04d}.png"))
        self._idx += 1

    def stop(self) -> int:
        self.timer.stop()
        return self._idx

    def encode(self, out_dir: Path) -> list[Path]:
        """Encode frames to ``demo.mp4`` + ``demo.gif`` in *out_dir*."""
        frames = sorted(self._dir.glob("frame_*.png"))
        if not frames:
            return []
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print("ffmpeg not found — skipping video/gif encode")
            return []
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4 = out_dir / "demo.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(self.fps),
                "-i",
                str(self._dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
                str(mp4),
            ],
            check=True,
            capture_output=True,
        )
        gif = out_dir / "demo.gif"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(mp4),
                "-vf",
                f"fps={self.fps},scale=800:-1:flags=lanczos,split[s0][s1];"
                "[s0]palettegen[p];[s1][p]paletteuse",
                str(gif),
            ],
            check=True,
            capture_output=True,
        )
        return [mp4, gif]

    def cleanup(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)
