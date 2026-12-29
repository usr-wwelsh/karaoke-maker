"""Video rendering module for generating karaoke videos.

Visual behaviour (modelled on commercial karaoke players):
- Title card (song title / artist) at the start when the intro is long enough
- A lead-in progress bar during the intro and long instrumental breaks, with a
  4-3-2-1 countdown before singing resumes
- Up to four lyric lines in fixed screen slots. Lines fade in shortly before
  they are sung and fade out line-by-line after they have been sung
- A lead-in cue slides at constant speed toward the first word of a line that
  follows a pause and touches its first letter exactly when singing starts,
  then is absorbed into the word as it fills
- Progressive colour fill that wipes across each word as it is sung, paced by
  character-level timestamps when available (see alignment.py)
"""

import glob
import math
import os
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from lyrics_text import normalize_apostrophes, split_into_lines

# --- Colours -----------------------------------------------------------------
UNSUNG_COLOR = (255, 255, 255)
SUNG_COLOR = (40, 155, 245)
OUTLINE_COLOR = (15, 15, 35)
SHADOW_ALPHA = 140
BAR_EMPTY_COLOR = (245, 245, 245)
BAR_FILL_COLOR = SUNG_COLOR

# --- Layout (fractions of frame size) ----------------------------------------
NUM_SLOTS = 4
SLOT_FIRST_CENTER = 0.29     # vertical centre of the top slot
SLOT_SPACING = 0.118
FONT_SCALE = 0.082           # lyric font size (88 px at 1080p)
MAX_LINE_WIDTH = 0.86
BAR_CENTER = 0.56
BAR_WIDTH = 0.58
BAR_HEIGHT = 0.034
CUE_LENGTH = 0.85            # lead-in cue length / its height (= capital-letter height)
CUE_TRAVEL = 1.25            # distance the cue travels / its height
CUE_SOLID = 0.25             # head part of the cue at full opacity (the rest is a fade)

# --- Timing (seconds) ---------------------------------------------------------
FADE_IN = 0.35
FADE_OUT = 0.45
MIN_LEAD = 1.2          # a line is fully visible at least this long before it is sung
MAX_PREVIEW = 6.0       # ...and appears no earlier than this
BREAK_LEAD = 1.6        # first line after a break appears this long before it is sung
HOLD_AFTER = 0.5        # a finished line stays this long before fading out
CUE_MIN_GAP = 1.2       # show the lead-in cue when the singer has paused this long
CUE_DURATION = 1.0      # cue travel time; it reaches the first letter as singing starts
CUE_ABSORB = 0.6        # ...then shrinks into the word and fades out over this long
CUE_START_ALPHA = 0.15  # cue opacity when it starts moving (rises to 1 on arrival)
BREAK_MIN_GAP = 7.0     # show the progress bar for pauses at least this long
BAR_FADE_IN = 0.5
BAR_FADE_OUT = 0.9
COUNTDOWN_FROM = 4
TITLE_DURATION = 5.0
END_FADE = 1.0


class _Line:
    """A display line: words, pre-rendered images, fill keypoints and schedule."""

    def __init__(self, idx: int, words: List[Dict], group: int = 0, part: int = 0, parts: int = 1):
        self.idx = idx
        self.words = words
        self.group = group          # source lyric line (wrapped lines share a group)
        self.part = part
        self.parts = parts
        self.text = " ".join(w["word"] for w in words)
        self.start = words[0]["start"]
        self.end = max(w["end"] for w in words)
        self.unsung = None
        self.sung = None
        self.x = 0
        self.y = 0
        self.text_x0 = 0
        self.ink_x0 = 0             # left edge of the first letter (with outline)
        self.cap_top = 0            # capital-letter band, for the lead-in cue
        self.cap_bottom = 0
        self.kp_t = None
        self.kp_x = None
        self.appear = 0.0
        self.vanish = 0.0
        self.slot = 0
        self.cue = None             # (t0, t1) when the lead-in cue is shown
        self.first_after_break = False
        self.gap_before = 0.0

    def alpha(self, t: float) -> float:
        if t < self.appear or t >= self.vanish + FADE_OUT:
            return 0.0
        if t < self.appear + FADE_IN:
            return (t - self.appear) / FADE_IN
        if t >= self.vanish:
            return 1.0 - (t - self.vanish) / FADE_OUT
        return 1.0

    def fill_px(self, t: float) -> int:
        return int(np.interp(t, self.kp_t, self.kp_x, left=0.0, right=float(self.sung.width)))


def _with_alpha(img: Image.Image, alpha: int) -> Image.Image:
    """Return img with its alpha channel scaled by alpha/255."""
    if alpha >= 255:
        return img
    r, g, b, a = img.split()
    a = a.point([v * alpha // 255 for v in range(256)])
    return Image.merge("RGBA", (r, g, b, a))


class VideoRenderer:
    """Handles karaoke video generation."""

    def __init__(self, progress_callback: Optional[Callable] = None):
        """
        Args:
            progress_callback: Optional callback(message, progress_percent, detail_message, detail_percent)
        """
        self.progress_callback = progress_callback
        self.fps = 25
        self.resolution = (1920, 1080)
        self._font_cache = {}

    def _update_progress(self, message=None, percent=None, detail_message=None, detail_percent=None):
        if self.progress_callback:
            self.progress_callback(message, percent, detail_message, detail_percent)

    # ------------------------------------------------------------------ assets

    def _create_gradient_background(self, width: int, height: int,
                                    colors: Tuple[Tuple[int, int, int], Tuple[int, int, int]]) -> Image.Image:
        """Vertical gradient from colors[0] (top) to colors[1] (bottom)."""
        top, bottom = np.array(colors[0], float), np.array(colors[1], float)
        ratio = np.linspace(0.0, 1.0, height)[:, None]
        rows = (top * (1 - ratio) + bottom * ratio).astype(np.uint8)
        return Image.fromarray(np.repeat(rows[:, None, :], width, axis=1), "RGB")

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Get a bold TrueType font (cached)."""
        if size in self._font_cache:
            return self._font_cache[size]
        font_paths = [
            '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
            '/usr/share/fonts/liberation/LiberationSans-Bold.ttf',
            '/usr/share/fonts/noto/NotoSans-Bold.ttf',
            '/usr/share/fonts/TTF/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            'C:\\Windows\\Fonts\\arialbd.ttf',
            'C:\\Windows\\Fonts\\arial.ttf',
            '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
            '/System/Library/Fonts/Helvetica.ttc',
            '/Library/Fonts/Arial.ttf',
        ]
        candidates = [p for p in font_paths if os.path.exists(p)]
        candidates += glob.glob('/usr/share/fonts/**/*.ttf', recursive=True)
        for path in candidates:
            try:
                font = ImageFont.truetype(path, size)
                self._font_cache[size] = font
                return font
            except Exception:
                continue
        raise RuntimeError(
            "No TrueType fonts found on system! "
            "Please install fonts: sudo apt install fonts-dejavu-core"
        )

    def _render_text(self, text: str, font, fill, stroke: int,
                     shadow_offset: int, blur: float) -> Tuple[Image.Image, int]:
        """Render outlined text with a soft drop shadow. Returns (RGBA image, padding)."""
        ascent, descent = font.getmetrics()
        pad = stroke + shadow_offset + int(blur * 2) + 4
        width = int(math.ceil(font.getlength(text))) + 2 * pad
        height = ascent + descent + 2 * pad

        shadow_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(shadow_mask).text(
            (pad + shadow_offset, pad + shadow_offset), text, font=font,
            fill=SHADOW_ALPHA, stroke_width=stroke, stroke_fill=SHADOW_ALPHA)
        if blur > 0:
            shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(blur))
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        img.putalpha(shadow_mask)

        text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        ImageDraw.Draw(text_layer).text(
            (pad, pad), text, font=font, fill=tuple(fill) + (255,),
            stroke_width=stroke, stroke_fill=OUTLINE_COLOR + (255,))
        return Image.alpha_composite(img, text_layer), pad

    # ------------------------------------------------------------------ layout

    def _build_lines(self, words: List[Dict], font, max_width: int) -> List[_Line]:
        """Group words into display lines (by 'line' key), wrapping long lines."""
        words = [dict(w, word=normalize_apostrophes(str(w["word"]))) for w in words
                 if str(w.get("word", "")).strip()]
        words.sort(key=lambda w: w["start"])
        if words and any("line" not in w for w in words):
            split_into_lines(words)

        groups: List[List[Dict]] = []
        for w in words:
            if groups and groups[-1][-1]["line"] == w["line"]:
                groups[-1].append(w)
            else:
                groups.append([w])

        space = font.getlength(" ")
        lines = []
        for group_id, group in enumerate(groups):
            widths = [font.getlength(w["word"]) for w in group]
            total = sum(widths) + space * (len(group) - 1)
            parts = max(1, math.ceil(total / max_width))
            target = total / parts
            wrapped, current, current_w = [], [], 0.0
            for w, ww in zip(group, widths):
                needed = ww if not current else current_w + space + ww
                if current and (needed > max_width or (current_w >= target * 0.9 and needed > target * 1.08)):
                    wrapped.append(current)
                    current, needed = [], ww
                current.append(w)
                current_w = needed
            if current:
                wrapped.append(current)
            for part, part_words in enumerate(wrapped):
                lines.append(_Line(len(lines), part_words, group_id, part, len(wrapped)))
        return lines

    def _prepare_line_graphics(self, line: _Line, font, stroke: int, shadow: int, blur: float):
        """Render sung/unsung images and the time -> fill-pixel keypoints."""
        line.unsung, pad = self._render_text(line.text, font, UNSUNG_COLOR, stroke, shadow, blur)
        line.sung, _ = self._render_text(line.text, font, SUNG_COLOR, stroke, shadow, blur)
        line.text_x0 = pad

        _, cap_top, _, baseline = font.getbbox("H")
        line.cap_top = pad + cap_top - stroke // 2
        line.cap_bottom = pad + baseline + stroke // 2

        # Keypoints are placed on each word's visible ink (outline included), so
        # the fill becomes visible exactly at the word's start time.
        kp: List[Tuple[float, float]] = []
        offset = 0
        for w in line.words:
            word = w["word"]
            pen = pad + font.getlength(line.text[:offset])
            ink_left, _, ink_right, _ = font.getbbox(word)
            left = pen + ink_left - stroke
            right = pen + ink_right + stroke
            if offset == 0:
                line.ink_x0 = int(round(left))
            start, end = float(w["start"]), max(float(w["end"]), float(w["start"]) + 0.02)
            kp.append((start, left))
            for ci, ct in sorted(w.get("chars") or []):
                if 0 < ci < len(word) and start < ct < end:
                    kp.append((float(ct), pad + font.getlength(line.text[:offset + ci])))
            kp.append((end, right))
            offset += len(word) + 1
        times = np.maximum.accumulate(np.array([k[0] for k in kp]))
        xs = np.maximum.accumulate(np.array([k[1] for k in kp]))
        line.kp_t, line.kp_x = times, xs

    def _schedule(self, lines: List[_Line], title_end: float) -> List[Tuple[float, float]]:
        """
        Decide when each line appears/vanishes, which slot it uses, where the
        lead-in cues go, and where the break progress bars are.

        Returns:
            List of (bar_start, singing_resumes) for each progress bar.
        """
        breaks = []
        for i, line in enumerate(lines):
            prev = lines[i - 1] if i else None
            gap_before = line.start - (prev.end if prev else 0.0)
            if prev is not None and prev.group == line.group:
                appear = prev.appear          # wrapped continuation shows with its first part
            elif prev is None or gap_before >= BREAK_MIN_GAP:
                line.first_after_break = True
                appear = line.start - BREAK_LEAD - FADE_IN
            else:
                anchor = prev.appear if prev.first_after_break else prev.start
                appear = min(anchor, line.start - MIN_LEAD - FADE_IN)
                appear = max(appear, line.start - MAX_PREVIEW, prev.appear)
            line.appear = max(0.0, appear)
            line.vanish = line.end + HOLD_AFTER
            line.gap_before = gap_before

        # Slot assignment: fill slots top to bottom, wrap around, and restart
        # at the top whenever the screen has emptied. Parts of a wrapped lyric
        # line always go in consecutive slots.
        occupant: List[Optional[_Line]] = [None] * NUM_SLOTS
        next_slot = 0
        for line in lines:
            if line.part == 0:
                if all(o is None or o.vanish + FADE_OUT <= line.appear for o in occupant):
                    next_slot = 0
                if next_slot + min(line.parts, NUM_SLOTS) > NUM_SLOTS:
                    next_slot = 0
            slot = next_slot
            occ = occupant[slot]
            if occ is not None and occ.vanish + FADE_OUT > line.appear:
                occ.vanish = max(occ.end + 0.1, min(occ.vanish, line.appear - FADE_OUT))
                line.appear = max(line.appear, occ.vanish + FADE_OUT)
            line.slot = slot
            occupant[slot] = line
            next_slot = (slot + 1) % NUM_SLOTS

        # Lead-in cue for lines sung after a pause (needs the line on screen)
        for line in lines:
            if line.gap_before >= CUE_MIN_GAP:
                t0 = line.start - min(CUE_DURATION, line.gap_before - 0.2)
                t0 = max(t0, line.appear + FADE_IN * 0.5)
                if t0 < line.start - 0.2:
                    line.cue = (t0, line.start)

        # Progress bars for the intro and long instrumental breaks
        for i, line in enumerate(lines):
            if not line.first_after_break:
                continue
            if i == 0:
                bar_start = title_end + 0.3 if title_end > 0 else 0.5
            else:
                bar_start = max(l.vanish + FADE_OUT for l in lines[:i]) + 0.2
            if line.start - bar_start >= BREAK_MIN_GAP * 0.6:
                breaks.append((bar_start, line.start))
        return breaks

    # ------------------------------------------------------------------ public

    def generate_karaoke_video(
        self,
        original_audio_path: str,
        aligned_lyrics: List[Dict],
        output_path: str,
        background_image: Optional[str] = None,
        gradient_colors: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
        title: Optional[str] = None,
        artist: Optional[str] = None,
    ) -> None:
        """
        Generate a karaoke video.

        Args:
            original_audio_path: Audio track for the video (usually the instrumental)
            aligned_lyrics: Word dicts with 'word', 'start', 'end' and optionally
                'line' (display line index) and 'chars' ([[char_index, time], ...])
            output_path: Output MP4 path
            background_image: Optional custom background image
            gradient_colors: Optional gradient (top, bottom) RGB tuples
            title, artist: Optional text for the opening title card
        """
        self._update_progress("Preparing video rendering...", 0)
        width, height = self.resolution

        if background_image and os.path.exists(background_image):
            background = Image.open(background_image).convert("RGB").resize(self.resolution)
        else:
            background = self._create_gradient_background(
                width, height, gradient_colors or ((30, 60, 114), (142, 45, 226)))

        duration = self._probe_duration(original_audio_path)
        if duration is None:
            duration = (max(w["end"] for w in aligned_lyrics) + 3.0) if aligned_lyrics else 10.0

        # Lyric graphics
        self._update_progress("Laying out lyrics...", 3)
        font_size = int(height * FONT_SCALE)
        font = self._get_font(font_size)
        stroke = max(2, round(font_size * 0.065))
        shadow = max(2, round(font_size * 0.05))
        blur = font_size * 0.04
        lines = self._build_lines(aligned_lyrics, font, int(width * MAX_LINE_WIDTH))
        for line in lines:
            self._prepare_line_graphics(line, font, stroke, shadow, blur)

        title_img = None
        title_end = 0.0
        if (title or artist) and lines and lines[0].start >= TITLE_DURATION + 3.0:
            title_img = self._render_title_card(title, artist)
            title_end = TITLE_DURATION
        breaks = self._schedule(lines, title_end)

        for line in lines:
            line.x = (width - line.unsung.width) // 2
            center = height * (SLOT_FIRST_CENTER + SLOT_SPACING * line.slot)
            line.y = int(center - line.unsung.height / 2)

        bar = self._BarGraphics(self, width, height)
        cue_h = lines[0].cap_bottom - lines[0].cap_top if lines else 0

        self._update_progress("Rendering and encoding video...", 5)
        total_frames = int(duration * self.fps)

        def frames():
            black = Image.new("RGB", self.resolution, (0, 0, 0))
            prev_key, prev_bytes = None, None
            visible_from = 0
            for n in range(total_frames):
                t = n / self.fps
                key = []
                draws = []

                if title_img is not None and t < title_end:
                    a = min(1.0, t / 0.5, (title_end - t) / 0.5)
                    key.append(("title", int(a * 255)))
                    draws.append(("title", int(a * 255)))

                for b_start, b_end in breaks:
                    if b_start <= t < b_end:
                        a = min(1.0, (t - b_start) / BAR_FADE_IN, (b_end - t) / BAR_FADE_OUT)
                        progress = (t - b_start) / (b_end - b_start)
                        remaining = b_end - t
                        digit = math.ceil(remaining) if remaining <= COUNTDOWN_FROM else 0
                        state = ("bar", int(a * 255), int(progress * bar.inner_w), digit)
                        key.append(state)
                        draws.append(state)

                while visible_from < len(lines) and lines[visible_from].vanish + FADE_OUT <= t:
                    visible_from += 1
                for line in lines[visible_from:]:
                    if line.appear > t:
                        if line.appear > t + MAX_PREVIEW + 1:
                            break
                        continue
                    a = int(line.alpha(t) * 255)
                    if a <= 0:
                        continue
                    if line.cue and line.cue[0] <= t < line.cue[1] + CUE_ABSORB:
                        state = self._cue_state(line, t, a, cue_h)
                        if state:
                            key.append(state)
                            draws.append(state)
                    state = ("line", line.idx, a, line.fill_px(t))
                    key.append(state)
                    draws.append(state)

                fade = 0
                if t > duration - END_FADE:
                    fade = int(min(1.0, (t - (duration - END_FADE)) / END_FADE) * 255)
                key.append(fade)

                key = tuple(key)
                if key != prev_key:
                    frame = background.copy()
                    for d in draws:
                        if d[0] == "title":
                            img = _with_alpha(title_img, d[1])
                            frame.paste(img, (0, 0), img)
                        elif d[0] == "bar":
                            bar.draw(frame, *d[1:])
                        elif d[0] == "line":
                            self._draw_line(frame, lines[d[1]], d[2], d[3])
                        elif d[0] == "cue":
                            self._draw_cue(frame, lines[d[1]], *d[2:])
                    if fade:
                        frame = Image.blend(frame, black, fade / 255.0)
                    prev_key, prev_bytes = key, frame.tobytes()
                yield prev_bytes

                if n % self.fps == 0:
                    pct = n / max(total_frames, 1) * 100
                    self._update_progress("Rendering and encoding video...", 5 + pct * 0.9,
                                          f"Frame {n}/{total_frames} ({pct:.1f}%)", pct)

        self._encode(frames(), original_audio_path, output_path)
        self._update_progress("Video generation complete", 100, "", 100)

    # ----------------------------------------------------------------- drawing

    def _draw_line(self, frame: Image.Image, line: _Line, alpha: int, fill_px: int):
        unsung = _with_alpha(line.unsung, alpha)
        frame.paste(unsung, (line.x, line.y), unsung)
        if fill_px > 0:
            sung = _with_alpha(line.sung.crop((0, 0, min(fill_px, line.sung.width), line.sung.height)), alpha)
            frame.paste(sung, (line.x, line.y), sung)

    @staticmethod
    def _cue_state(line: _Line, t: float, line_alpha: int, cue_h: int) -> Optional[Tuple]:
        """
        Lead-in cue at time t: ("cue", line idx, alpha, head x, length).

        The cue's head moves at constant speed and reaches the first letter's
        outline exactly when the line's first word starts; it then stays there,
        shrinking into the word and fading out.
        """
        t0, t1 = line.cue
        length_full = int(round(cue_h * CUE_LENGTH))
        arrive_x = line.x + line.ink_x0
        if t < t1:
            p = (t - t0) / (t1 - t0)
            head = arrive_x - int(round(cue_h * CUE_TRAVEL * (1.0 - p)))
            length = length_full
            strength = CUE_START_ALPHA + (1.0 - CUE_START_ALPHA) * p
        else:
            u = (t - t1) / CUE_ABSORB
            head = arrive_x
            length = int(round(length_full * (1.0 - u)))
            strength = 1.0 - u
        alpha = int(line_alpha * strength)
        if alpha <= 0 or length < 2:
            return None
        return ("cue", line.idx, alpha, head, length)

    def _draw_cue(self, frame: Image.Image, line: _Line, alpha: int, head_x: int, length: int):
        """Outlined block in the sung colour, fading from transparent at its tail
        to solid at its head; head_x is the x just right of the head's outline."""
        h = line.cap_bottom - line.cap_top
        border = max(2, h // 18)
        tile = Image.new("RGBA", (length, h), OUTLINE_COLOR + (255,))
        if length > border:     # while being absorbed it can shrink to just its outline
            ImageDraw.Draw(tile).rectangle([0, border, length - 1 - border, h - 1 - border],
                                           fill=SUNG_COLOR + (255,))
        ramp = np.clip(np.arange(length) / max(1.0, (length - 1) * (1.0 - CUE_SOLID)), 0.0, 1.0)
        mask = np.repeat((ramp * alpha).astype(np.uint8)[None, :], h, axis=0)
        tile.putalpha(Image.fromarray(mask, "L"))
        frame.paste(tile, (head_x - length, line.y + line.cap_top), tile)

    class _BarGraphics:
        """Break/intro progress bar with countdown digits."""

        def __init__(self, renderer, width, height):
            self.w = int(width * BAR_WIDTH)
            self.h = max(12, int(height * BAR_HEIGHT))
            self.border = max(3, self.h // 9)
            self.inner_w = self.w - 2 * self.border
            self.x = (width - self.w) // 2
            self.cy = int(height * BAR_CENTER)
            digit_font = renderer._get_font(int(height * 0.12))
            stroke = max(3, int(height * 0.006))
            self.digits = {
                n: renderer._render_text(str(n), digit_font, UNSUNG_COLOR, stroke, stroke, stroke)[0]
                for n in range(1, COUNTDOWN_FROM + 1)
            }

        def draw(self, frame: Image.Image, alpha: int, fill_px: int, digit: int):
            tile = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(tile)
            radius = self.h // 4
            d.rounded_rectangle([0, 0, self.w - 1, self.h - 1], radius=radius, fill=OUTLINE_COLOR + (255,))
            b = self.border
            d.rounded_rectangle([b, b, self.w - 1 - b, self.h - 1 - b], radius=max(1, radius - b),
                                fill=BAR_EMPTY_COLOR + (255,))
            if fill_px > 0:
                d.rounded_rectangle([b, b, b + fill_px, self.h - 1 - b], radius=max(1, radius - b),
                                    fill=BAR_FILL_COLOR + (255,))
            tile = _with_alpha(tile, alpha)
            frame.paste(tile, (self.x, self.cy - self.h // 2), tile)
            if digit:
                img = _with_alpha(self.digits[digit], alpha)
                frame.paste(img, (self.x + self.w // 2 - img.width // 2, self.cy - img.height // 2), img)

    def _render_title_card(self, title: Optional[str], artist: Optional[str]) -> Image.Image:
        width, height = self.resolution
        card = Image.new("RGBA", self.resolution, (0, 0, 0, 0))
        y = int(height * 0.36)
        for text, scale in ((title, 0.085), (artist, 0.055)):
            if not text:
                continue
            font = self._get_font(int(height * scale))
            stroke = max(2, int(height * scale * 0.06))
            img, _ = self._render_text(text, font, UNSUNG_COLOR, stroke, stroke, stroke)
            if img.width > width * 0.92:
                img = img.resize((int(width * 0.92), int(img.height * width * 0.92 / img.width)), Image.LANCZOS)
            card.alpha_composite(img, ((width - img.width) // 2, y))
            y += int(img.height * 1.05)
        return card

    # ---------------------------------------------------------------- encoding

    @staticmethod
    def _probe_duration(audio_path: str) -> Optional[float]:
        try:
            result = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', audio_path],
                capture_output=True, text=True, timeout=10)
            return float(result.stdout.strip())
        except Exception:
            return None

    @staticmethod
    def _select_encoder() -> Tuple[str, List[str]]:
        """Use NVENC on a compatible NVIDIA GPU, otherwise libx264."""
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7:
                result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'],
                                        capture_output=True, text=True, timeout=5)
                if 'h264_nvenc' in result.stdout:
                    print("Using GPU encoding (h264_nvenc)")
                    return 'h264_nvenc', ['-preset', 'p4', '-cq', '23']
        except Exception:
            pass
        return 'libx264', ['-preset', 'veryfast', '-crf', '21']

    def _encode(self, frames, audio_path: str, output_path: str) -> None:
        """Pipe raw RGB frames into FFmpeg and mux with the audio."""
        codec, codec_args = self._select_encoder()
        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{self.resolution[0]}x{self.resolution[1]}',
            '-pix_fmt', 'rgb24', '-r', str(self.fps),
            '-i', '-',
            '-i', audio_path,
            '-c:v', codec, *codec_args,
            '-c:a', 'aac', '-b:a', '192k',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-shortest',
            output_path,
        ]
        with tempfile.TemporaryFile() as err:
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=err)
            try:
                for frame_bytes in frames:
                    process.stdin.write(frame_bytes)
            except BrokenPipeError:
                pass  # FFmpeg stopped reading; its exit code decides below
            except BaseException:
                process.kill()
                raise
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            self._update_progress("Finalizing video encoding...", 96)
            process.wait()
            if process.returncode != 0:
                err.seek(0)
                tail = err.read().decode(errors='replace')[-1500:]
                raise RuntimeError(f"FFmpeg encoding failed (code {process.returncode}):\n{tail}")


# Predefined gradient presets
GRADIENT_PRESETS = {
    'blue_purple': ((30, 60, 114), (142, 45, 226)),
    'sunset': ((255, 94, 77), (255, 149, 0)),
    'ocean': ((0, 76, 155), (0, 164, 189)),
    'forest': ((34, 139, 34), (0, 100, 0)),
    'fire': ((255, 69, 0), (178, 34, 34)),
    'night': ((25, 25, 112), (72, 61, 139)),
}
