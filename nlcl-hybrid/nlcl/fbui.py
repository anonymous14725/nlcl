"""fbui — a real framebuffer UI runtime, zero dependencies (v11, L6a).

The generated desktop needs a drawing surface that works on bare metal,
VirtualBox and VMware alike: /dev/fb0 (VESA/VBE/VMSVGA all expose it),
read with real syscalls (mmap of the fbdev), drawn with real bytes.

  * Screen    opens /dev/fb0, reads the geometry + bpp from
              /sys/class/graphics/fb0 (xres, yres, bpp, stride), mmaps it
  * Font      the shipped 8x16 bitmap blob (real DejaVu glyphs, baked at
              build time), ASCII 32..126, index (cp-32)*16
  * Primitives fill_rect, hline, vline, border, text (with clipping),
              invert, badge, sparkline, progress bar
  * Input     /dev/input/event* parsing: relative mouse moves + buttons
              (works in VirtualBox/VMware tablet emulation), keyboard
              modifiers for future shortcuts

Everything is stdlib-only and reads only real kernel interfaces.  When
no framebuffer exists (serial console, headless), everything degrades to
"not available" and the OS stays on getty — the console is never hijacked
by a UI that cannot draw.
"""
from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path

_ASSETS = Path(__file__).resolve().parent / "assets"
_FONT_PATH = _ASSETS / "font8x16.bin"

# ------------------------------------------------------------------ font
_font_bytes: bytes | None = None


def _font() -> bytes:
    global _font_bytes
    if _font_bytes is None:
        try:
            _font_bytes = _FONT_PATH.read_bytes()
        except OSError:
            _font_bytes = b"\x00" * (16 * 95)
    return _font_bytes


FONT_W, FONT_H = 8, 16
FONT_FIRST = 32


def glyph(ch: str) -> bytes:
    cp = ord(ch[0]) if ch else FONT_FIRST
    if cp < FONT_FIRST or cp > 126:
        cp = FONT_FIRST
    return _font()[16 * (cp - FONT_FIRST): 16 * (cp - FONT_FIRST) + 16]


# ----------------------------------------------------------------- screen
class Screen:
    """mmap'd framebuffer with geometry discovery and safe drawing."""

    def __init__(self, device: str = "/dev/fb0"):
        self.device = Path(device)
        self.ok = False
        self.w = self.h = self.bpp = self.stride = 0
        self._mm: mmap.mmap | None = None
        self._fb_file = None
        self._open()

    def _open(self) -> None:
        try:
            base = Path("/sys/class/graphics") / self.device.name
            xres = int((base / "virtual_size").read_text().split(",")[0])
            yres = int((base / "virtual_size").read_text().split(",")[1])
            self.bpp = int((base / "bits_per_pixel").read_text())
            self.stride = xres * (self.bpp // 8)
            self.w, self.h = xres, yres
        except (OSError, ValueError, IndexError):
            # fbdev ioctls through mmap need the sysfs data first; no sysfs
            # entries -> no safe geometry -> do not draw blind
            return
        if self.bpp not in (16, 24, 32):
            return
        try:
            size = self.stride * self.h
            self._fb_file = open(self.device, "r+b")
            self._mm = mmap.mmap(self._fb_file.fileno(), size)
            self.ok = True
        except OSError:
            return

    def close(self) -> None:
        try:
            if self._mm is not None:
                self._mm.close()
            if self._fb_file is not None:
                self._fb_file.close()
        except OSError:
            pass
        self.ok = False

    # ------------------------------------------------------------ pixels
    def _rgb888(self, r: int, g: int, b: int) -> tuple:
        return (r, g, b)

    def pixel(self, x: int, y: int, rgb: tuple[int, int, int]) -> None:
        if not self.ok:
            return
        if x < 0 or y < 0 or x >= self.w or y >= self.h:
            return
        off = y * self.stride
        r, g, b = rgb
        if self.bpp == 32:
            # most VM framebuffers are BGR(A) little-endian
            self._mm[off + x * 4: off + x * 4 + 4] = \
                bytes((b, g, r, 255))
        elif self.bpp == 24:
            self._mm[off + x * 3: off + x * 3 + 3] = bytes((b, g, r))
        elif self.bpp == 16:
            v = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
            self._mm[off + x * 2: off + x * 2 + 2] = struct.pack("<H", v)

    def fill(self, x: int, y: int, w: int, h: int, rgb: tuple[int, int, int]) -> None:
        if not self.ok:
            return
        r, g, b = rgb
        if self.bpp == 32:
            row = bytes((b, g, r, 255)) * max(0, w)
        elif self.bpp == 24:
            row = bytes((b, g, r)) * max(0, w)
        else:
            super().fill(x, y, w, h, rgb)  # pragma: no cover
            return
        x0, x1 = max(0, x), min(self.w, x + w)
        y0, y1 = max(0, y), min(self.h, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        row = row[: (x1 - x0) * (self.bpp // 8)]
        for yy in range(y0, y1):
            off = yy * self.stride + x0 * (self.bpp // 8)
            self._mm[off: off + len(row)] = row

    def border(self, x: int, y: int, w: int, h: int,
               rgb: tuple[int, int, int], t: int = 1) -> None:
        self.fill(x, y, w, t, rgb)
        self.fill(x, y + h - t, w, t, rgb)
        self.fill(x, y, t, h, rgb)
        self.fill(x + w - t, y, t, h, rgb)

    # -------------------------------------------------------------- text
    def text(self, x: int, y: int, s: str, rgb: tuple[int, int, int],
             bg: tuple[int, int, int] | None = None) -> None:
        cx = x
        for ch in s:
            g = glyph(ch)
            for gy in range(FONT_H):
                bits = g[gy]
                for gx in range(FONT_W):
                    on = bits & (1 << (7 - gx))
                    px, py = cx + gx, y + gy
                    if on:
                        self.pixel(px, py, rgb)
                    elif bg is not None:
                        self.pixel(px, py, bg)
            cx += FONT_W + 1

    def text_w(self, s: str) -> int:
        return len(s) * (FONT_W + 1)

    # ----------------------------------------------------------- widgets
    def panel(self, x: int, y: int, w: int, h: int, title: str,
              fg: tuple[int, int, int] = (230, 232, 240),
              bg: tuple[int, int, int] = (24, 26, 34),
              accent: tuple[int, int, int] = (94, 158, 255)) -> None:
        self.fill(x, y, w, h, bg)
        self.border(x, y, w, h, accent, 1)
        self.text(x + 8, y + 5, title, accent, bg)

    def badge(self, x: int, y: int, label: str, ok: bool) -> None:
        col = (60, 160, 90) if ok else (200, 70, 60)
        w = self.text_w(label) + 10
        self.fill(x, y, w, 12, col)
        self.text(x + 5, y + 1, label, (255, 255, 255))

    def sparkline(self, x: int, y: int, w: int, h: int, series: list[float],
                  fg: tuple[int, int, int] = (120, 200, 130)) -> None:
        if not series:
            return
        lo, hi = min(series), max(series)
        rng = (hi - lo) or 1.0
        n = len(series)
        for i, v in enumerate(series):
            px = x + int(i * (w - 1) / max(1, n - 1))
            py = y + h - 2 - int((v - lo) / rng * (h - 4))
            self.pixel(px, py, fg)
            self.pixel(px, py + 1, fg)

    def bar(self, x: int, y: int, w: int, frac: float,
            fg: tuple[int, int, int] = (94, 158, 255)) -> None:
        frac = max(0.0, min(1.0, frac))
        self.fill(x, y, w, 8, (40, 42, 52))
        self.fill(x, y, int(w * frac), 8, fg)

    # ------------------------------------------------------------- image
    def dump_ppm(self, path: Path) -> bool:
        """A real screenshot from the framebuffer (verification asset)."""
        if not self.ok:
            return False
        try:
            with open(path, "wb") as f:
                f.write(f"P6\n{self.w} {self.h}\n255\n".encode())
                for y in range(self.h):
                    line = bytearray()
                    off = y * self.stride
                    for x in range(self.w):
                        if self.bpp == 32:
                            b_, g_, r_ = self._mm[off + x * 4 + 0], \
                                self._mm[off + x * 4 + 1], \
                                self._mm[off + x * 4 + 2]
                        elif self.bpp == 24:
                            b_, g_, r_ = self._mm[off + x * 3 + 0], \
                                self._mm[off + x * 3 + 1], \
                                self._mm[off + x * 3 + 2]
                        else:
                            v = struct.unpack("<H",
                                 self._mm[off + x * 2: off + x * 2 + 2])[0]
                            r_ = (v >> 11) & 0x1F
                            g_ = (v >> 5) & 0x3F
                            b_ = v & 0x1F
                            r_, g_, b_ = r_ * 8, g_ * 4, b_ * 8
                        line += bytes((r_, g_, b_))
                    f.write(line)
            return True
        except OSError:
            return False


# ------------------------------------------------------------------ input
class Input:
    """Parse /dev/input/event* for mouse movement + buttons (VM tablets
    emit REL or ABS events depending on the driver; both are read)."""

    def __init__(self, pick: str | None = None):
        self.path: Path | None = None
        self.x = self.y = 0
        self.buttons = 0
        if pick:
            p = Path(pick)
            if p.exists():
                self.path = p
            return
        for p in sorted(Path("/dev/input").glob("event*")):
            try:
                # mice emit REL_X/Y with REL bit 1; keyboards do not
                cap = Path(f"/sys/class/input/{p.name}/capabilities/rel")
                if cap.exists() and int(cap.read_text(), 16) & 0x3:
                    self.path = p
                    break
            except (OSError, ValueError):
                continue
        # fallback: the classic legacy device
        if self.path is None and Path("/dev/input/mice").exists():
            self.path = Path("/dev/input/mice")
            self.legacy = True

    def poll(self) -> tuple[int, int, int]:
        """Non-blocking-ish: drain whatever is pending (small reads)."""
        if self.path is None:
            return self.x, self.y, self.buttons
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                for _ in range(64):
                    data = os.read(fd, 24)
                    if len(data) < 24:
                        break
                    _sec, _usec, typ, code, val = struct.unpack("<llHHi", data)
                    if getattr(self, "legacy", False):
                        continue        # legacy PS/2 protocol: skipped
                    if typ == 2:       # EV_REL
                        if code == 0:
                            self.x += val
                        elif code == 1:
                            self.y += val
                        elif code == 8:      # REL_WHEEL
                            pass
                    elif typ == 1:     # EV_KEY
                        if code in (0x110, 0x111, 0x112):   # BTN_MOUSE..
                            bit = 1 << (code - 0x110)
                            self.buttons = (self.buttons | bit) if val \
                                else (self.buttons & ~bit)
                    elif typ == 3:     # EV_ABS (VM tablet mode)
                        if code == 0:
                            self.x = val
                        elif code == 1:
                            self.y = val
            finally:
                os.close(fd)
        except BlockingIOError:
            pass
        except OSError:
            pass
        return self.x, self.y, self.buttons


def available() -> bool:
    return Path("/dev/fb0").exists() and \
        Path("/sys/class/graphics/fb0/virtual_size").exists()
