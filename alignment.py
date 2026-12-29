"""Forced alignment of lyrics to audio.

Uses torchaudio's MMS_FA model (a multilingual wav2vec2 CTC model trained for
forced alignment) to place every *character* of the lyrics on the audio
timeline at 20 ms resolution. Character times drive the progressive
(sub-word) fill in the video renderer.

CTC models are "peaky": a character is emitted for a frame or two and the rest
of a sustained note is labelled blank. So the aligned span of a word's last
character marks roughly where that character *starts*, not where the singer
stops holding the note. Word end times are therefore estimated separately
(see `_finalize_word_ends`): from vocal energy when an isolated vocal stem is
available (Demucs), otherwise from a heuristic.
"""

import difflib
import io
import math
import os
import re
import sys
from contextlib import redirect_stderr
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from lyrics_text import alignment_chars

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320                      # wav2vec2 frame hop
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE  # 20 ms

CHUNK_SEC = 30.0     # audio fed to the model at once (memory grows quadratically)
CONTEXT_SEC = 1.5    # extra audio on each side of a chunk, discarded afterwards

LEGATO_GAP = 0.30    # words closer than this are treated as sung back-to-back
MAX_SUSTAIN = 4.0    # longest note we will extend a word end to
# With an isolated vocal stem, frames more than SILENCE_DB below the song's loud
# level are "silent": letters can't sit there and a word can't pause across them
SILENCE_DB = 35.0
SILENCE_TOKEN_COST = 4.0
SILENCE_GAP_COST = 0.3
# Written pauses in the lyrics ("Yeah... yo"): no cost for a gap after these.
# Commas are left out - in lyrics they are mostly grammar, not pauses.
PAUSE_MARKS = ("...", "…", "—", "–")
RELIABLE_MIN_SEC = 0.04   # shorter transcription words are not used as anchors
# A transcription word longer than this is a held note or a stretched guess:
# its start is unreliable, so its first letter may fall anywhere in its span
LONG_WORD_SEC = 1.0
HOLD_DROP_DB = 12.0  # a held note ends when the voice falls this far below the word's peak
ROUGH_END_MARGIN = 0.3   # never run a fill more than this past the transcription's word end
MIN_WORD_SEC = 0.08
INTERP_WORD_SEC = 0.35   # assumed word length when a word's timing must be guessed

MATCH_SIMILARITY = 0.6   # fuzzy word similarity needed to anchor a lyric word to the transcript
# Mean character log-prob below which a line keeps its rough (transcription)
# timing. Kept low: on test songs even "low confidence" alignments placed lines
# far closer to the real vocal onsets than Whisper's own word timestamps.
MIN_CONFIDENCE = -7.0
GAP_COST_IN_WORD = 0.03  # per-frame cost of a pause between letters of one word
# Letters of a word that has a transcription timestamp are pulled toward it:
# free within +-ROUGH_TOLERANCE seconds, ROUGH_COST log-prob per second beyond.
# Without this, weak evidence (fast rap over a beat) let letters drift ~1 s.
# The pull is only applied to a line whose free alignment looks broken: a word
# (not line-final) whose letters spread much longer than the transcription's
# own length for it. Applying it everywhere hurt songs where the transcription's
# timing is the less reliable of the two.
STRETCH_MIN = 0.6
DRIFT_LIMIT = 0.5
MAX_LINE_SHIFT = 1.5
ROUGH_TOLERANCE = 0.35
FIRST_CHAR_TOLERANCE = 0.25
# The first word of a line is where transcription timestamps are least reliable
# (Whisper often starts it early); its first letter gets a wider window
LINE_START_EARLY_TOLERANCE = 0.25
LINE_START_LATE_TOLERANCE = 0.8
ROUGH_COST = 15.0
# Reference words the transcription misheard get an expected start interpolated
# between matched neighbours, with a looser window
EXPECT_TOLERANCE = 0.6
EXPECT_MAX_SPAN = 8.0     # only interpolate between matches this close in time
EXPECT_MAX_RUN = 8        # ...and across at most this many unmatched words
GAP_COST_IN_LINE = 0.01  # ...and between words of one line (keeps lines compact)


class ProgressCapture(io.StringIO):
    """Captures stderr and forwards tqdm-style percentages to a callback."""

    def __init__(self, callback: Optional[Callable] = None, original_stream=None):
        super().__init__()
        self.callback = callback
        self.original_stream = original_stream

    def write(self, text):
        if self.original_stream:
            self.original_stream.write(text)
            self.original_stream.flush()
        if text and text.strip() and self.callback:
            match = re.search(r'(\d+)%', text)
            if match:
                self.callback(None, None, text.strip()[-80:], int(match.group(1)))
        return len(text)

    def flush(self):
        if self.original_stream:
            self.original_stream.flush()
        super().flush()


def ctc_forced_align(
    log_probs: np.ndarray,
    targets: Sequence[int],
    blank: int = 0,
    gap_penalty: Optional[np.ndarray] = None,
    token_windows: Optional[np.ndarray] = None,
    window_cost: float = 0.0,
    silent: Optional[np.ndarray] = None,
    in_word_gap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    CTC Viterbi forced alignment.

    Args:
        log_probs: (frames, classes) log-probabilities
        targets: token ids to align, in order (no blanks)
        blank: blank token id
        gap_penalty: optional per-frame cost (>= 0) for the blank *before*
            each target token, e.g. to keep the letters of a word together
        token_windows: optional (len(targets), 2) array of [first, last] frame
            where each token is expected (use +-inf for "anywhere")
        window_cost: cost per frame of distance outside a token's window
        silent: optional bool per frame, True where the (isolated) voice is
            silent: letters there cost SILENCE_TOKEN_COST per frame, and so
            does SILENCE_GAP_COST for a pause inside a word (a held note is
            never silent)
        in_word_gap: bool per token, True if the blank before it is inside a word

    Returns:
        (len(targets), 2) int array of [first_frame, last_frame] per token.
    """
    num_frames = log_probs.shape[0]
    num_tokens = len(targets)
    num_states = 2 * num_tokens + 1
    if num_tokens == 0:
        return np.zeros((0, 2), dtype=np.int64)

    ext = np.full(num_states, blank, dtype=np.int64)
    ext[1::2] = targets
    # A token may skip the blank before it unless it repeats the previous token
    can_skip = np.zeros(num_states, dtype=bool)
    if num_tokens > 1:
        can_skip[3::2] = ext[3::2] != ext[1:-2:2]
    state_bias = np.zeros(num_states)
    if gap_penalty is not None:
        state_bias[0:-1:2] = -np.asarray(gap_penalty, dtype=float)

    silence_bias = None
    if silent is not None and np.any(silent):
        silence_bias = np.zeros(num_states)
        silence_bias[1::2] = -SILENCE_TOKEN_COST
        if in_word_gap is not None:
            silence_bias[0:-1:2][np.asarray(in_word_gap, dtype=bool)] = -SILENCE_GAP_COST

    use_windows = token_windows is not None and window_cost > 0
    if use_windows:
        win_lo = np.asarray(token_windows, dtype=float)[:, 0]
        win_hi = np.asarray(token_windows, dtype=float)[:, 1]
        prior = np.zeros(num_states)

    def window_bias(t):
        prior[1::2] = -window_cost * np.maximum(0.0, np.maximum(win_lo - t, t - win_hi))
        return prior

    neg = -1e30
    alpha = np.full(num_states, neg)
    alpha[0] = log_probs[0, ext[0]] + state_bias[0]
    alpha[1] = log_probs[0, ext[1]] + (window_bias(0)[1] if use_windows else 0.0)
    if silence_bias is not None and silent[0]:
        alpha[:2] += silence_bias[:2]
    backptr = np.zeros((num_frames, num_states), dtype=np.uint8)

    prev1 = np.empty(num_states)
    prev2 = np.empty(num_states)
    for t in range(1, num_frames):
        prev1[0] = neg
        prev1[1:] = alpha[:-1]
        prev2[:2] = neg
        prev2[2:] = alpha[:-2]
        prev2[~can_skip] = neg

        best = alpha.copy()
        choice = np.zeros(num_states, dtype=np.uint8)
        take1 = prev1 > best
        best[take1] = prev1[take1]
        choice[take1] = 1
        take2 = prev2 > best
        best[take2] = prev2[take2]
        choice[take2] = 2

        alpha = best + log_probs[t, ext] + state_bias
        if use_windows:
            alpha += window_bias(t)
        if silence_bias is not None and silent[t]:
            alpha += silence_bias
        backptr[t] = choice

    if num_states > 1 and alpha[-2] > alpha[-1]:
        state = num_states - 2
    else:
        state = num_states - 1
    if alpha[state] < neg / 2:
        raise ValueError("Audio is too short to align this many characters")

    states = np.empty(num_frames, dtype=np.int64)
    for t in range(num_frames - 1, -1, -1):
        states[t] = state
        state -= backptr[t, state]

    is_token = states % 2 == 1
    frames = np.nonzero(is_token)[0]
    token_idx = (states[is_token] - 1) // 2
    spans = np.zeros((num_tokens, 2), dtype=np.int64)
    spans[:, 0] = num_frames
    np.minimum.at(spans[:, 0], token_idx, frames)
    np.maximum.at(spans[:, 1], token_idx, frames)
    return spans


def vocal_level_db(wave: np.ndarray, num_frames: int) -> np.ndarray:
    """Per-frame (20 ms) level in dB of an isolated vocal stem."""
    usable = min(len(wave) // FRAME_SAMPLES, num_frames)
    frames = wave[:usable * FRAME_SAMPLES].reshape(usable, FRAME_SAMPLES)
    db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-8)
    if usable < num_frames:
        db = np.concatenate([db, np.full(num_frames - usable, db.min() if usable else -160.0)])
    return db


def silent_frames(level_db: np.ndarray) -> np.ndarray:
    """Frames where the isolated vocal is clearly silent (with a 40 ms margin)."""
    threshold = max(np.percentile(level_db, 10) + 10.0, np.percentile(level_db, 95) - SILENCE_DB)
    padded = np.pad(level_db, 2, mode="edge")
    neighbourhood_max = np.max([padded[k:k + len(level_db)] for k in range(5)], axis=0)
    return neighbourhood_max < threshold


def _finalize_word_ends(
    words: List[Dict],
    duration: float,
    level_db: Optional[np.ndarray] = None,
) -> None:
    """
    Set each word's 'end' (when its fill should complete).

    Words sung back-to-back end where the next word starts. Otherwise the note
    may be held: with an isolated vocal stem, the word lasts until the voice
    drops HOLD_DROP_DB below the word's own peak (a song-wide threshold let
    backing vocals and reverb drag fills out); without one, vowel-final words
    (held notes) are extended more than consonant-final ones. A transcription
    end time, when there is one, caps the result.
    """
    for i, w in enumerate(words):
        core_end = w["_core_end"]
        next_start = words[i + 1]["start"] if i + 1 < len(words) else duration
        gap = next_start - core_end

        if gap <= LEGATO_GAP:
            w["end"] = max(next_start, w["start"] + MIN_WORD_SEC)
            continue

        limit = min(next_start - 0.05, core_end + MAX_SUSTAIN)
        if w.get("_rough") and "end" in w:
            limit = min(limit, max(core_end, w["end"] + ROUGH_END_MARGIN))

        if level_db is not None:
            first = int(w["start"] / FRAME_SEC)
            frame = min(int(core_end / FRAME_SEC), len(level_db) - 1)
            threshold = level_db[first:frame + 5].max() - HOLD_DROP_DB
            last_frame = min(int(limit / FRAME_SEC), len(level_db) - 1)
            quiet_run = 0
            end_frame = frame
            while frame <= last_frame:
                if level_db[frame] >= threshold:
                    quiet_run = 0
                    end_frame = frame + 1
                else:
                    quiet_run += 1
                    if quiet_run > 5:   # tolerate 100 ms dips (consonants, vibrato)
                        break
                frame += 1
            end = end_frame * FRAME_SEC
        else:
            chars = w.get("_chars", "")
            if chars and chars[-1] in "aeiouy":
                end = core_end + min(0.6 * gap, 0.8)
            else:
                end = core_end + min(0.35 * gap, 0.25)

        w["end"] = max(min(max(end, core_end), limit, next_start), w["start"] + MIN_WORD_SEC)


def _interpolate_missing(words: List[Dict], window: Optional[Tuple[float, float]] = None) -> None:
    """
    Give words without timing (numbers, symbols, unmatched words) times between
    their timed neighbours; runs at the start/end of a line are packed against
    the nearest timed word.
    """
    i = 0
    n = len(words)
    while i < n:
        if "_core_end" in words[i]:
            i += 1
            continue
        j = i
        while j < n and "_core_end" not in words[j]:
            j += 1
        count = j - i
        if i > 0 and j < n:
            left, right = words[i - 1]["_core_end"], words[j]["start"]
        elif j < n:      # leading run: pack just before the first timed word
            right = words[j]["start"]
            left = right - INTERP_WORD_SEC * count
        elif i > 0:      # trailing run: pack just after the last timed word
            left = words[i - 1]["_core_end"]
            right = left + INTERP_WORD_SEC * count
        else:            # nothing timed at all
            left = window[0] if window else 0.0
            right = min(window[1], left + INTERP_WORD_SEC * count) if window else left + INTERP_WORD_SEC * count
        left = max(0.0, left)
        step = max(right - left, MIN_WORD_SEC * count) / count
        for k in range(i, j):
            words[k]["start"] = left + step * (k - i)
            words[k]["_core_end"] = words[k]["start"] + step
            words[k]["chars"] = []
        i = j


def text_align(ref: List[str], hyp: List[str]) -> List[Optional[int]]:
    """
    Match two word sequences (reference lyrics vs. a transcription) with a
    Needleman-Wunsch alignment using fuzzy word similarity.

    Gaps are affine (opening a gap costs more than extending it), which keeps
    matched runs contiguous, and unmatched transcription words at the very end
    are slightly cheaper than anywhere else. Together these make a phrase that
    is sung twice but written once bind, as a whole, to its first occurrence.

    Returns:
        For each reference word, the index of its matching transcription word or None.
    """
    def norm(word):
        return alignment_chars(word)[0].replace("'", "")

    a = [norm(w) for w in ref]
    b = [norm(w) for w in hyp]
    n, m = len(a), len(b)
    if not n or not m:
        return [None] * n
    cache: Dict[Tuple[str, str], float] = {}

    def similarity(x, y):
        if x == y:
            return 1.0 if x else 0.0
        if not x or not y:
            return 0.0
        key = (x, y)
        if key not in cache:
            sm = difflib.SequenceMatcher(None, x, y)
            cache[key] = sm.ratio() if sm.quick_ratio() >= 0.5 else 0.0
        return cache[key]

    gap_open, gap_extend = -0.6, -0.25
    tail_open, tail_extend = -0.5, -0.2
    neg = -1e9
    # Three states per cell: 0 = match (diagonal), 1 = skip lyric word, 2 = skip transcript word
    prev = [[neg] * (m + 1) for _ in range(3)]
    prev[0][0] = 0.0
    for j in range(1, m + 1):
        prev[2][j] = gap_open + gap_extend * (j - 1)
    pointers = [[bytearray(m + 1) for _ in range(3)] for _ in range(n + 1)]
    for j in range(2, m + 1):
        pointers[0][2][j] = 2

    for i in range(1, n + 1):
        cur = [[neg] * (m + 1) for _ in range(3)]
        cur[1][0] = gap_open + gap_extend * (i - 1)
        pointers[i][1][0] = 1 if i > 1 else 0
        pm, px, py = prev
        cm, cx, cy = cur
        ptr_m, ptr_x, ptr_y = pointers[i]
        ai = a[i - 1]
        for j in range(1, m + 1):
            s0, s1, s2 = pm[j - 1], px[j - 1], py[j - 1]
            if s0 >= s1 and s0 >= s2:
                best, p = s0, 0
            elif s1 >= s2:
                best, p = s1, 1
            else:
                best, p = s2, 2
            cm[j] = best + 2 * similarity(ai, b[j - 1]) - 1
            ptr_m[j] = p

            s0, s1, s2 = pm[j] + gap_open, px[j] + gap_extend, py[j] + gap_open
            if s0 >= s1 and s0 >= s2:
                cx[j], ptr_x[j] = s0, 0
            elif s1 >= s2:
                cx[j], ptr_x[j] = s1, 1
            else:
                cx[j], ptr_x[j] = s2, 2

            s0, s1, s2 = cm[j - 1] + gap_open, cx[j - 1] + gap_open, cy[j - 1] + gap_extend
            if s2 >= s0 and s2 >= s1:
                cy[j], ptr_y[j] = s2, 2
            elif s0 >= s1:
                cy[j], ptr_y[j] = s0, 0
            else:
                cy[j], ptr_y[j] = s1, 1
        prev = cur

    best, i, j, state = neg, n, m, 0
    for jj in range(m + 1):
        tail = m - jj
        tail_cost = 0.0 if tail == 0 else tail_open + tail_extend * (tail - 1)
        for st in range(3):
            if prev[st][jj] + tail_cost > best:
                best, j, state = prev[st][jj] + tail_cost, jj, st

    matches: List[Optional[int]] = [None] * n
    while i > 0 or j > 0:
        p = pointers[i][state][j]
        if state == 0:
            if similarity(a[i - 1], b[j - 1]) >= MATCH_SIMILARITY:
                matches[i - 1] = j - 1
            i -= 1
            j -= 1
        elif state == 1:
            i -= 1
        else:
            j -= 1
        state = p
    return matches


def _needs_prior(words: List[Dict], owners: List[Tuple[int, int]], spans: np.ndarray,
                 frame_offset: int) -> Optional[float]:
    """
    Check a free alignment of one block for signs that it went wrong.

    Returns None if it looks plausible, otherwise the time shift (seconds) to
    apply to the transcription times before using them as a pull. Signs:
      - a word that isn't last in its line has letters spread much longer than
        STRETCH_MIN and the transcription's own length for it (a genuinely held
        note is long in the transcription too)
      - a word's offset from its transcription time differs from the line's
        typical offset by more than DRIFT_LIMIT (a whole line shifted against
        the transcription is fine: transcription timing is often off that way)
    """
    first: Dict[int, int] = {}
    last: Dict[int, int] = {}
    for (wi, _), (a, _b) in zip(owners, spans):
        first.setdefault(wi, a)
        last[wi] = a
    offsets = {wi: (f + frame_offset) * FRAME_SEC - words[wi]["start"]
               for wi, f in first.items()
               if words[wi].get("_rough") and words[wi]["end"] - words[wi]["start"] <= LONG_WORD_SEC}
    shift = float(np.clip(np.median(list(offsets.values())), -MAX_LINE_SHIFT, MAX_LINE_SHIFT)) if offsets else 0.0

    broken = False
    for wi, f in first.items():
        w = words[wi]
        mid_line = wi + 1 < len(words) and words[wi + 1]["line"] == w["line"]
        if mid_line:
            spread = (last[wi] - f) * FRAME_SEC
            limit = max(STRETCH_MIN, 1.5 * (w["end"] - w["start"]) + 0.3) if w.get("_rough") else STRETCH_MIN + 0.2
            broken |= spread > limit
        if wi in offsets and wi > 0 and words[wi - 1]["line"] == w["line"]:
            broken |= abs(offsets[wi] - shift) > DRIFT_LIMIT
    return shift if broken else None


def _reliable_timing(word: Dict) -> bool:
    """
    Whether a transcription word's timestamps are usable as an anchor. Where
    Whisper is unsure it collapses words to zero length ("the" 7.12-7.12).
    (It also stretches words over seconds - "streets" 7.12-11.42 - but then
    the span still covers the word; see LONG_WORD_SEC.)
    """
    return word["end"] - word["start"] >= RELIABLE_MIN_SEC


def _expect_unmatched(words: List[Dict]) -> None:
    """
    Expected start ('_expect') for reference words the transcription didn't
    match, spread by letter count between the matched words either side.
    """
    anchors = [i for i, w in enumerate(words) if w.get("_rough")]
    for a, b in zip(anchors, anchors[1:]):
        t0, t1 = words[a]["start"], words[b]["start"]
        if b - a < 2 or b - a - 1 > EXPECT_MAX_RUN or not 0 < t1 - t0 <= EXPECT_MAX_SPAN:
            continue
        lengths = [max(1, len(alignment_chars(words[k]["word"])[0])) for k in range(a, b)]
        total = float(sum(lengths))
        elapsed = lengths[0]
        for k in range(a + 1, b):
            words[k]["_expect"] = t0 + (t1 - t0) * elapsed / total
            elapsed += lengths[k - a]


def _blocks_from_anchors(words: List[Dict], duration: float, pad: float, min_anchors: int = 2) -> List[Dict]:
    """
    Turn roughly-timed words (marked '_rough') into alignment blocks.

    A line with enough rough-timed words is "anchored" and gets its own window
    around its rough position. Consecutive lines without anchors are merged
    into one block searched within the gap between the neighbouring anchors.
    """
    by_line: Dict[int, List[Dict]] = {}
    for w in words:
        by_line.setdefault(w["line"], []).append(w)

    blocks: List[Dict] = []
    for lid in sorted(by_line):
        ws = by_line[lid]
        timed = [k for k, w in enumerate(ws) if w.get("_rough")]
        if timed:
            # Matches can land on different repeats of a phrase: keep only the
            # ones consistent with the line's median position
            median = float(np.median([ws[k]["start"] for k in timed]))
            reach = max(4.0, 0.6 * len(ws))
            if any(w["word"].rstrip("\"'”’)").endswith(("...", "…", "—")) for w in ws[:-1]):
                reach += 6.0   # "Yeah... yo, check" - the lyrics say there's a pause
            for k in timed:
                if abs(ws[k]["start"] - median) > reach:
                    ws[k].pop("_rough", None)
            timed = [k for k in timed if ws[k].get("_rough")]
        # A single fuzzy word match is too weak to place a line on its own
        needed = max(min_anchors, math.ceil(0.3 * len(ws)))
        if len(timed) >= needed:
            first, last = timed[0], timed[-1]
            blocks.append({
                "lines": [lid], "anchored": True,
                "rough_start": ws[first]["start"], "rough_end": ws[last]["end"],
                "start": ws[first]["start"] - pad - INTERP_WORD_SEC * first,
                "end": ws[last]["end"] + pad + INTERP_WORD_SEC * (len(ws) - 1 - last),
            })
        else:
            for w in ws:
                w.pop("_rough", None)
            if blocks and not blocks[-1]["anchored"]:
                blocks[-1]["lines"].append(lid)
            else:
                blocks.append({"lines": [lid], "anchored": False})

    for k, block in enumerate(blocks):
        prev_block = blocks[k - 1] if k > 0 else None
        next_block = blocks[k + 1] if k + 1 < len(blocks) else None
        next_start = next_block["rough_start"] if next_block and next_block["anchored"] else None
        if block["anchored"]:
            if next_start is not None:
                block["end"] = max(block["rough_end"] + 0.3, min(block["end"], next_start + 0.5))
        else:
            block["start"] = (prev_block["rough_end"] - 0.5) if prev_block else 0.0
            block["end"] = (next_start + 0.5) if next_start is not None else duration
        block["start"] = max(0.0, block["start"])
        block["end"] = min(duration, block["end"])
    return blocks


def _enforce_order(words: List[Dict]) -> None:
    """Make word (and character) start times non-decreasing."""
    last = 0.0
    for w in words:
        if w["start"] < last:
            w["start"] = last
        w["chars"] = [[ci, max(t, w["start"])] for ci, t in w.get("chars", [])]
        w["_core_end"] = max(w.get("_core_end", w["start"]), w["start"] + MIN_WORD_SEC)
        last = w["start"]


def _strip_private(words: List[Dict]) -> List[Dict]:
    for w in words:
        for key in [k for k in w if k.startswith("_")]:
            del w[key]
    return words


def match_to_transcription(lines: List[List[str]], transcribed: List[Dict]) -> List[Dict]:
    """
    Fallback when the alignment model is unavailable: give reference words the
    timing of matching words in a Whisper transcription (sequential fuzzy match).
    """
    def clean(word):
        return alignment_chars(word)[0].replace("'", "")

    trans = [(clean(t["word"]), t) for t in transcribed]
    result = []
    t_idx = 0
    for line_no, line in enumerate(lines):
        for word in line:
            target = clean(word)
            best = None
            for i in range(t_idx, min(t_idx + 10, len(trans))):
                candidate = trans[i][0]
                if candidate == target:
                    best = i
                    break
                if best is None and target and candidate and (
                        candidate.startswith(target[:3]) or target.startswith(candidate[:3])):
                    best = i
            if best is None and t_idx < len(trans):
                best = t_idx
            if best is not None:
                src = trans[best][1]
                start, end = src["start"], src["end"]
                t_idx = best + 1
            else:
                prev_end = result[-1]["end"] if result else 0.0
                start, end = prev_end, prev_end + 0.4
            result.append({"word": word, "start": start, "end": end, "line": line_no})
    return result


class LyricsAligner:
    """Character-level forced alignment of lyrics to (ideally isolated) vocals."""

    def __init__(self, progress_callback: Optional[Callable] = None):
        self.progress_callback = progress_callback
        self.model = None
        self.dictionary = None
        self.device = self._get_device()
        self.block_confidences: List[Tuple[bool, float]] = []  # (anchored, mean char log-prob)

    def _get_device(self):
        """Get the appropriate device (CPU or CUDA), checking GPU compatibility."""
        if not torch.cuda.is_available():
            return 'cpu'
        try:
            major, minor = torch.cuda.get_device_capability(0)
            if major < 7:
                print(f"GPU detected (capability {major}.{minor}) but incompatible with PyTorch")
                print("Using CPU mode for alignment")
                return 'cpu'
            return 'cuda'
        except Exception as e:
            print(f"Error checking GPU: {e}")
            return 'cpu'

    def _update_progress(self, message=None, percent=None, detail_message=None, detail_percent=None):
        if self.progress_callback:
            self.progress_callback(message, percent, detail_message, detail_percent)

    def _load_model(self):
        if self.model is not None:
            return
        self._update_progress(
            "Loading alignment model...", 5,
            "First run downloads the MMS_FA model (~1.2 GB) to ~/.cache/torch", 0)
        import torchaudio
        bundle = torchaudio.pipelines.MMS_FA
        capture = ProgressCapture(self._update_progress, sys.stderr)
        with redirect_stderr(capture):
            self.model = bundle.get_model(with_star=False).to(self.device).eval()
        self.dictionary = bundle.get_dict(star=None)
        self._update_progress("Alignment model loaded", 10, "", 100)

    @staticmethod
    def _load_audio(path: str) -> np.ndarray:
        """Load audio as mono float32 at 16 kHz."""
        import torchaudio
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        mono = torch.from_numpy(data.mean(axis=1))
        if sr != SAMPLE_RATE:
            mono = torchaudio.functional.resample(mono, sr, SAMPLE_RATE)
        return mono.numpy()

    def _compute_emissions(self, wave: np.ndarray, cache_path: Optional[str] = None) -> np.ndarray:
        """Frame-level log-probabilities for the whole track, computed in chunks."""
        if cache_path and os.path.exists(cache_path):
            return np.load(cache_path)

        self._load_model()
        total = len(wave)
        num_frames = max(1, (total - 400) // FRAME_SAMPLES + 1)
        chunk = int(CHUNK_SEC * SAMPLE_RATE)
        context = int(CONTEXT_SEC * SAMPLE_RATE)
        out = None
        starts = list(range(0, total, chunk))

        with torch.inference_mode():
            for n, start in enumerate(starts):
                self._update_progress(
                    "Analysing vocals for alignment...", 15 + 55 * n / len(starts),
                    f"Alignment model: chunk {n + 1}/{len(starts)}", 100 * n / len(starts))
                stop = min(total, start + chunk)
                lo = max(0, start - context)
                hi = min(total, stop + context)
                segment = torch.from_numpy(wave[lo:hi]).unsqueeze(0).to(self.device)
                if segment.shape[1] < 400:
                    continue
                emission, _ = self.model(segment)
                emission = emission[0].float().cpu().numpy()
                if out is None:
                    out = np.full((num_frames, emission.shape[1]), -1e4, dtype=np.float32)
                    out[:, 0] = 0.0  # blank where nothing was computed
                f_start = start // FRAME_SAMPLES
                f_stop = num_frames if stop >= total else stop // FRAME_SAMPLES
                offset = (start - lo) // FRAME_SAMPLES
                piece = emission[offset:offset + (f_stop - f_start)]
                out[f_start:f_start + len(piece)] = piece

        if out is None:
            raise ValueError("Audio is too short to align")
        if cache_path:
            try:
                np.save(cache_path, out)
            except OSError:
                pass
        return out

    def _prepare(self, words: List[Dict]) -> Tuple[List[int], List[Tuple[int, int]], np.ndarray]:
        """
        Token ids for all alignable characters, (word index, display char index)
        for each, and the per-frame cost of the gap before each character:
        pauses inside a word cost most, between words of a line a little,
        between lines nothing.
        """
        tokens, owners, gaps, windows, in_word = [], [], [], [], []
        prev_word = prev_line = None
        prev_pause = False
        for wi, w in enumerate(words):
            chars, indices = alignment_chars(w["word"])
            w["_chars"] = chars
            first = rest = (-np.inf, np.inf)
            if w.get("_rough"):
                # Transcription word starts are fairly reliable, their ends much less so
                if w["end"] - w["start"] > LONG_WORD_SEC:
                    first = (w["start"] - FIRST_CHAR_TOLERANCE, w["end"])
                elif w["line"] != prev_line:
                    first = (w["start"] - LINE_START_EARLY_TOLERANCE, w["start"] + LINE_START_LATE_TOLERANCE)
                else:
                    first = (w["start"] - FIRST_CHAR_TOLERANCE, w["start"] + FIRST_CHAR_TOLERANCE)
                rest = (w["start"] - ROUGH_TOLERANCE, w["end"] + ROUGH_TOLERANCE)
            elif "_expect" in w:
                first = (w["_expect"] - EXPECT_TOLERANCE, w["_expect"] + EXPECT_TOLERANCE)
                # later letters: allow for the word's length, but not a free run
                # into the next line (where they can steal its first sounds)
                rest = (first[0], first[1] + 0.08 * len(chars) + 0.2)
            for k, (c, ci) in enumerate(zip(chars, indices)):
                windows.append(first if k == 0 else rest)
                in_word.append(prev_word == wi)
                if prev_word == wi:
                    gaps.append(GAP_COST_IN_WORD)
                elif prev_line == w["line"] and not prev_pause:
                    gaps.append(GAP_COST_IN_LINE)
                else:   # new line, or the lyrics mark a pause ("Yeah... yo")
                    gaps.append(0.0)
                tokens.append(self.dictionary[c])
                owners.append((wi, ci))
                prev_word, prev_line = wi, w["line"]
            if chars:
                prev_pause = w["word"].rstrip("\"'”’)").endswith(PAUSE_MARKS)
        self._windows = np.array(windows, dtype=float).reshape(-1, 2)
        self._in_word = np.array(in_word, dtype=bool)
        return tokens, owners, np.array(gaps)

    @staticmethod
    def _apply_spans(words, owners, spans, frame_offset=0):
        for w in words:
            w["chars"] = []
            w.pop("_core_end", None)
        for (wi, ci), (first, last) in zip(owners, spans):
            w = words[wi]
            t0 = (first + frame_offset) * FRAME_SEC
            t1 = (last + frame_offset + 1) * FRAME_SEC
            if not w["chars"]:
                w["start"] = t0
            w["chars"].append([ci, round(t0, 3)])
            w["_core_end"] = t1

    def _ensure_dictionary(self):
        if self.dictionary is None:
            import torchaudio
            self.dictionary = torchaudio.pipelines.MMS_FA.get_dict(star=None)

    def _load(self, vocals_path: str) -> Tuple[np.ndarray, float, np.ndarray]:
        self._ensure_dictionary()
        self._update_progress("Loading vocals for alignment...", 12)
        wave = self._load_audio(vocals_path)
        emissions = self._compute_emissions(wave, vocals_path + ".mmsfa.npy")
        return wave, len(wave) / SAMPLE_RATE, emissions

    def _align_blocks(self, words: List[Dict], blocks: List[Dict], emissions: np.ndarray,
                      silent: Optional[np.ndarray] = None) -> int:
        """
        Character-level alignment of each block of lines inside its time window.

        Each block is {'lines': [line ids], 'start': s, 'end': e, 'anchored': bool}.
        Words must carry a rough 'start'/'end' when '_rough' is set; anchored
        blocks whose alignment is not confident fall back to those rough times.

        Returns:
            Number of blocks aligned at character level.
        """
        num_frames = len(emissions)
        by_line: Dict[int, List[Dict]] = {}
        for w in words:
            by_line.setdefault(w["line"], []).append(w)

        prev_end = 0.0
        aligned = 0
        self.block_confidences = []
        for bi, block in enumerate(blocks):
            self._update_progress(None, None, f"Aligning line {bi + 1}/{len(blocks)}",
                                  100 * bi / max(len(blocks), 1))
            group = [w for lid in block["lines"] for w in by_line.get(lid, [])]
            if not group:
                continue
            win_start = max(prev_end, block["start"], 0.0)
            win_end = max(block["end"], win_start + 0.1)
            f0 = int(win_start / FRAME_SEC)
            f1 = min(num_frames, int(np.ceil(win_end / FRAME_SEC)))

            tokens, owners, gaps = self._prepare(group)
            done = False
            if tokens and f1 - f0 >= 2 * len(tokens):
                window = emissions[f0:f1]
                quiet = dict(silent=silent[f0:f1], in_word_gap=self._in_word) if silent is not None else {}
                spans = ctc_forced_align(window, tokens, gap_penalty=gaps, **quiet)
                has_prior = np.isfinite(self._windows).any()
                if has_prior and ROUGH_COST > 0:
                    shift = _needs_prior(group, owners, spans, f0)
                    if shift is not None:
                        # Re-align with letters pulled toward the transcription's
                        # word times, corrected by the line's typical offset
                        spans = ctc_forced_align(window, tokens, gap_penalty=gaps,
                                                 token_windows=(self._windows + shift) / FRAME_SEC - f0,
                                                 window_cost=ROUGH_COST * FRAME_SEC, **quiet)
                confidence = float(np.mean([window[a:b + 1, tok].max()
                                            for (a, b), tok in zip(spans, tokens)]))
                self.block_confidences.append((block["anchored"], confidence))
                if confidence >= MIN_CONFIDENCE or not block["anchored"]:
                    self._apply_spans(group, owners, spans, frame_offset=f0)
                    done = True
                    aligned += 1
            if not done:
                # Keep the rough (transcription) timing; characters spread evenly
                for w in group:
                    w["chars"] = []
                    w.pop("_core_end", None)
                    if w.get("_rough"):
                        w["start"] = max(w["start"], prev_end)
                        w["_core_end"] = max(w["end"], w["start"] + MIN_WORD_SEC)
            _interpolate_missing(group, window=(win_start, win_end))
            prev_end = max(w["_core_end"] for w in group)
        return aligned

    def align_reference_lyrics(
        self,
        lines: List[List[str]],
        vocals_path: str,
        vocals_isolated: bool = False,
        transcript: Optional[List[Dict]] = None,
        pad: float = 1.5,
    ) -> List[Dict]:
        """
        Align reference lyrics (lines of display words) to the vocals.

        The words are first matched against a Whisper transcript to find roughly
        where each line is sung; each line is then aligned at character level
        within a window around that position. Runs of lines the transcript
        missed are aligned together within the gap between their neighbours.
        Without a transcript the whole song is aligned in one pass, which is
        only reliable when the lyrics cover everything that is sung.

        Returns:
            Word dicts: 'word', 'start', 'end', 'line', 'chars' ([[char_index, time], ...]).
        """
        self._ensure_dictionary()
        words = [{"word": w, "line": li} for li, line in enumerate(lines) for w in line]
        if not any(alignment_chars(w["word"])[0] for w in words):
            raise ValueError("No alignable (Latin-script) characters in the lyrics")

        wave, duration, emissions = self._load(vocals_path)
        self._update_progress("Aligning lyrics to vocals...", 75)

        if transcript:
            matches = text_align([w["word"] for w in words], [t["word"] for t in transcript])
            for w, m in zip(words, matches):
                if m is not None and _reliable_timing(transcript[m]):
                    w["start"], w["end"] = transcript[m]["start"], transcript[m]["end"]
                    w["_rough"] = True
            blocks = _blocks_from_anchors(words, duration, pad)
            _expect_unmatched(words)
            matched = sum(1 for m in matches if m is not None)
            print(f"Matched {matched}/{len(words)} reference words to the transcription")
        else:
            blocks = [{"lines": list(range(len(lines))), "start": 0.0,
                       "end": duration, "anchored": False}]

        level = vocal_level_db(wave, len(emissions)) if vocals_isolated else None
        silent = silent_frames(level) if level is not None else None
        aligned = self._align_blocks(words, blocks, emissions, silent)
        _enforce_order(words)
        print(f"Character-level alignment for {aligned}/{len(blocks)} line blocks")
        _finalize_word_ends(words, duration, level)
        self._update_progress("Alignment complete", 100, "", 100)
        return _strip_private(words)

    def refine_word_timings(
        self,
        words: List[Dict],
        vocals_path: str,
        vocals_isolated: bool = False,
        pad: float = 1.5,
    ) -> List[Dict]:
        """
        Refine roughly-timed words (e.g. from Whisper) to character-level timing,
        aligning each lyric line within a window around its rough position.
        Lines that cannot be aligned confidently keep their original timing.
        """
        words = [dict(w, _rough=_reliable_timing(w)) for w in words]
        for w in words:
            w.setdefault("line", 0)
        if not any(alignment_chars(w["word"])[0] for w in words):
            return _strip_private(words)

        wave, duration, emissions = self._load(vocals_path)
        blocks = _blocks_from_anchors(words, duration, pad, min_anchors=1)
        level = vocal_level_db(wave, len(emissions)) if vocals_isolated else None
        silent = silent_frames(level) if level is not None else None
        aligned = self._align_blocks(words, blocks, emissions, silent)
        _enforce_order(words)
        print(f"Refined {aligned}/{len(blocks)} lines to character-level timing")
        _finalize_word_ends(words, duration, level)
        self._update_progress("Alignment complete", 100, "", 100)
        return _strip_private(words)

    def cleanup(self):
        """Free the model."""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
