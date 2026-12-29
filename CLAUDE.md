# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Karaoke Maker is a Python GUI application that creates karaoke videos from MP3 files. It uses AI to transcribe vocals (Whisper), separates vocals from instrumentals (optional Demucs), aligns lyrics to timestamps, and renders animated karaoke videos (FFmpeg).

## Development Commands

### Setup
```bash
# Initial setup (creates venv, installs dependencies, checks FFmpeg)
./setup.sh

# Test dependencies are correctly installed
python test_setup.py
```

### Running the Application
```bash
# Standard run (auto-detects GPU/CPU)
python main.py

# Force CPU mode (if GPU compatibility issues)
./run-cpu.sh
# or
export CUDA_VISIBLE_DEVICES=-1
python main.py
```

### Optional: Installing Demucs
```bash
# Demucs is optional but recommended for better karaoke quality
# See INSTALL_DEMUCS.md for detailed instructions
./install-demucs.sh

# Manual installation (requires system dependencies)
# Ubuntu/Debian:
sudo apt install lame liblame-dev
pip install lameenc
pip install -U git+https://github.com/facebookresearch/demucs#egg=demucs
```

## Architecture

### Processing Pipeline

The application follows a sequential processing pipeline:

1. **Vocal Separation** (`audio_processor.py`): Uses Demucs to separate vocals from instrumentals. Falls back to using original audio if Demucs is not installed.
2. **Lyrics Acquisition** (`lyrics_handler.py`, `alignment.py`, `lyrics_text.py`):
   - Whisper transcribes the *original mix* with word-level timestamps (shown, editable, in the left pane).
     Not the Demucs vocals: separation artifacts raised word error rate (35% -> 43% on a test song)
   - Optional reference lyrics (right pane) replace the transcription; headings are stripped
   - Either way, `LyricsAligner` produces character-level timing with the MMS_FA CTC model
3. **Video Rendering** (`video_renderer.py`): frames rendered with PIL and piped to FFmpeg

### Core Modules

**main.py** - CustomTkinter GUI application
- Manages UI state and user interactions
- Coordinates processing pipeline in background threads
- Thread-safe progress updates via queue

**audio_processor.py** - VocalSeparator class
- Lazy-loads Demucs model (htdemucs preset)
- GPU compatibility checking (requires CUDA capability >= 7.0)
- Fallback mode: converts MP3 to WAV without separation if Demucs unavailable

**lyrics_handler.py** - LyricsHandler class
- Loads Whisper model for transcription (default: 'base' model)
- `transcribe_with_timestamps()`: Returns word-level timestamps directly from Whisper
- `lookup_lyrics()`: Uses azapi to scrape AZLyrics (unreliable, often blocked)

**alignment.py** - LyricsAligner class (character-level forced alignment)
- Emissions: torchaudio `MMS_FA` wav2vec2 model over the vocals in 30 s chunks (cached as `<vocals>.mmsfa.npy`)
- `ctc_forced_align()`: numpy CTC Viterbi (torchaudio's `forced_align` is deprecated); optional per-frame
  costs for pauses inside a word / line keep words compact
- Alignment runs per line inside a time window, never over the whole song in one pass: on full mixes the
  model sees too little of the voice to place lines globally. Windows come from Whisper word times
  (`refine_word_timings`) or, for reference lyrics, from fuzzy word matching against the transcript
  (`text_align` + `_blocks_from_anchors`); runs of unmatched lines are searched in the gap between anchors
- Each block is aligned freely first; if a word comes out implausibly stretched or drifts from the
  transcript relative to the rest of its line (`_needs_prior`), it is re-aligned with letters pulled
  toward the transcript's word times, shifted by the line's median offset (Whisper is often off for a
  whole line; pulling toward its raw times hurt singing). Fixed ~1 s fill errors on fast rap
- CTC is "peaky" (a held note is mostly blank frames), so word ends are estimated separately in
  `_finalize_word_ends`: with Demucs vocals, until the level drops 12 dB below the word's own peak
  (a song-wide threshold let backing vocals/reverb drag fills out), capped at the transcript's end + 0.3 s
- Output word dicts: `word`, `start`, `end`, `line`, `chars` (`[[char_index, time], ...]`)

**lyrics_text.py** - reference-lyrics parsing and heading removal, timestamped-transcript format
(`[start-end] word`, blank line between lyric lines), text normalisation for the aligner

**video_renderer.py** - VideoRenderer class
- 1920x1080 @ 25 FPS; style constants (colours, slot layout, fade/lead-in timings) at the top of the file
- `_schedule()` decides when each line appears/vanishes, its slot (4 slots, wrapped parts stay together),
  lead-in cues and intro/break progress bars
- Fill position comes from per-line keypoints (time -> x pixel) built from character timings;
  word keypoints sit on the visible ink (outline included), so a fill shows exactly at the word's start
- Lead-in cue (`_cue_state`/`_draw_cue`): moves at constant speed and touches the first letter's outline
  on the frame the line's first word starts, then shrinks into the word (modelled on Karafun)
- Identical consecutive frames are re-used; frames piped to FFmpeg via stdin

**utils.py** - Helper functions
- `extract_metadata()`: Extracts artist/title from MP3 ID3 tags using mutagen
- `sanitize_filename()`: Cleans filenames for safe saving

### Key Dependencies

- **CustomTkinter**: Modern dark-themed GUI framework
- **Whisper**: OpenAI's speech recognition for transcription and alignment
- **Demucs**: Meta's music source separation (optional)
- **azapi**: AZLyrics scraper (unreliable)
- **PyTorch**: ML framework for Whisper and Demucs
- **FFmpeg**: Video encoding (must be in system PATH)
- **Pillow**: Frame rendering

### GPU Compatibility

The codebase includes GPU compatibility checks in multiple modules:
- Checks CUDA capability with `torch.cuda.get_device_capability()`
- PyTorch 2.0+ requires CUDA capability >= 7.0
- Automatically falls back to CPU if GPU is incompatible or unavailable
- Older GPUs (capability < 7.0) will trigger CPU mode

Each module that uses PyTorch (`audio_processor.py`, `lyrics_handler.py`, `alignment.py`) independently checks GPU compatibility in `_get_device()` method.

### Processing Workflow

When an MP3 is selected, `_auto_extract_lyrics()` transcribes the original mix with Whisper (the lyrics
become editable straight away), then separates vocals/instrumental in the same background thread
(`_ensure_separated_audio()`, cached until another file is selected or the app closes).

When user clicks "Generate Karaoke Video":

1. `_generate_karaoke()` reads both lyrics panes, validates them and spawns a background thread
2. `_process_karaoke()` runs the pipeline:
   - `_ensure_separated_audio()` → vocals.wav, instrumental.wav (from the cache when present)
   - `_align_lyrics()` → word timings with character timestamps:
     - Reference lyrics (right pane, or plain text in the left pane): `LyricsAligner.align_reference_lyrics()`
     - Timestamped transcription (left pane): `LyricsAligner.refine_word_timings()`
     - If the alignment model can't be loaded, falls back to the transcription's word timings
   - VideoRenderer.generate_karaoke_video() → final MP4
   - Uses **instrumental.wav** (no vocals) as audio track
3. Progress updates via queue (`_update_progress()` → `progress_queue`)
4. Cleanup: free model memory, re-enable UI

### Thread Safety

- Main GUI runs on main thread
- Processing happens in daemon background threads
- Progress updates use `queue.Queue` for thread-safe communication
- UI updates scheduled with `self.after(0, lambda: ...)` to run on main thread

## Common Issues

### FFmpeg Not Found
- FFmpeg must be installed and in system PATH
- Test with: `ffmpeg -version`
- Application will fail if FFmpeg is missing

### GPU/CUDA Errors
- The app auto-detects GPU compatibility issues
- Fallback to CPU mode is automatic
- Force CPU with `export CUDA_VISIBLE_DEVICES=-1`
- See GPU_TROUBLESHOOTING.md for details

### Demucs Not Available
- App works without Demucs (uses original audio for transcription)
- Karaoke video will contain vocals if Demucs not installed
- For better quality, install Demucs separately

### AZLyrics Lookup Failures
- AZLyrics often blocks automated requests (rate limiting, bot detection)
- Recommend users use Auto-transcribe mode instead (more reliable)
- Lookup failure is expected and normal

### Model Downloads on First Run
- Whisper model (~140MB) downloads on first transcription
- Demucs model (~300MB) downloads on first separation (if installed)
- Models cached in `~/.cache/` for future use

## Code Modification Notes

### Changing Whisper Model Size
Edit the `model_size` parameter in `lyrics_handler.py` or `alignment.py`:
- 'tiny': Fastest, least accurate
- 'base': Default, good balance (recommended)
- 'small', 'medium': Better accuracy, slower
- 'large': Best accuracy, very slow

### Changing Video Resolution or FPS
Edit `video_renderer.py` `__init__()`:
```python
self.fps = 25  # Frames per second
self.resolution = (1920, 1080)  # Width x height
```
Layout is expressed as fractions of the frame size, so it scales with the resolution.

### Adding Gradient Presets
Add to `GRADIENT_PRESETS` dict in `video_renderer.py`:
```python
GRADIENT_PRESETS = {
    'preset_name': ((top_r, top_g, top_b), (bottom_r, bottom_g, bottom_b)),
}
```

### Changing Demucs Model
Edit `audio_processor.py` `_load_model()`:
```python
self.model = get_model('htdemucs')  # Options: htdemucs, htdemucs_ft, mdx, etc.
```
Note: htdemucs_ft is higher quality but 4x slower

## Dependencies Installation

Required:
```bash
pip install -r requirements.txt
```

Optional (Demucs):
```bash
# Install system dependencies first
# Ubuntu/Debian: sudo apt install lame liblame-dev
# Fedora: sudo dnf install lame lame-devel
# macOS: brew install lame
pip install lameenc
pip install -U git+https://github.com/facebookresearch/demucs#egg=demucs
```

## Repository Structure

```
karaoke-maker/
├── main.py                      # GUI application entry point
├── audio_processor.py           # Demucs vocal separation
├── lyrics_handler.py            # Whisper transcription + azapi lookup
├── alignment.py                 # Forced lyrics-to-audio alignment
├── video_renderer.py            # FFmpeg video rendering
├── utils.py                     # Metadata extraction helpers
├── requirements.txt             # Required dependencies
├── requirements-optional.txt    # Optional (Demucs)
├── setup.sh                     # Setup script (Linux/macOS)
├── run.sh / run-cpu.sh         # Run scripts
├── test_setup.py               # Dependency verification
├── assets/                      # Default backgrounds, fonts
├── packaging/                   # PyInstaller, Flatpak configs
└── *.md                        # Documentation
```
