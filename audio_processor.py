"""Audio processing module for vocal separation."""

import os
import sys
import re
import io
import threading
import torch
import torchaudio
from pathlib import Path
from typing import Callable, Optional, Tuple
import shutil
import soundfile as sf
import numpy as np
from contextlib import redirect_stderr


class ProgressCapture(io.StringIO):
    """Captures stderr/stdout and parses progress bars (tqdm, percentages, etc.)."""

    def __init__(self, callback: Optional[Callable] = None, original_stream=None):
        super().__init__()
        self.callback = callback
        self.original_stream = original_stream
        self.last_line = ""

    def write(self, text):
        """Override write to capture and parse progress."""
        # Also write to original stream
        if self.original_stream:
            self.original_stream.write(text)
            self.original_stream.flush()

        # Capture the text
        if text and text.strip():
            self.last_line = text
            self._parse_progress(text)

        return len(text)

    def _parse_progress(self, text):
        """Parse progress from various formats."""
        if not self.callback:
            return

        # Parse tqdm format: "9%|██████▋ | 11.7/128.7 [00:19<03:11, 1.64s/seconds]"
        tqdm_match = re.search(r'(\d+)%\|', text)
        if tqdm_match:
            percent = int(tqdm_match.group(1))
            # Extract additional info if available
            detail_match = re.search(r'\|\s*([\d.]+)/([\d.]+)', text)
            if detail_match:
                current = float(detail_match.group(1))
                total = float(detail_match.group(2))
                detail_msg = f"Processing: {current:.1f}/{total:.1f} ({percent}%)"
            else:
                detail_msg = f"Processing: {percent}%"

            # Call with detail progress only (don't override main progress)
            self.callback(None, None, detail_msg, percent)
            return

        # Parse simple percentage format: "45%"
        percent_match = re.search(r'(\d+)%', text)
        if percent_match:
            percent = int(percent_match.group(1))
            self.callback(None, None, text.strip(), percent)
            return

    def flush(self):
        """Override flush."""
        if self.original_stream:
            self.original_stream.flush()
        super().flush()


class VocalSeparator:
    """Handles vocal separation - uses Demucs if available, otherwise uses original audio."""

    def __init__(self, progress_callback: Optional[Callable] = None):
        """
        Initialize VocalSeparator.

        Args:
            progress_callback: Optional callback function(message, progress_percent, detail_message, detail_percent)
        """
        self.progress_callback = progress_callback
        self.model = None
        self.use_demucs = False
        self.isolated = False  # True once separate_vocals() produced a real vocal stem

        # Check GPU compatibility
        self.device = self._get_device()

        # Check if demucs is available
        try:
            import demucs
            self.use_demucs = True
        except ImportError:
            print("Demucs not available - will use original audio for transcription")
            self.use_demucs = False

    def _get_device(self):
        """Get the appropriate device (CPU or CUDA), checking GPU compatibility."""
        if not torch.cuda.is_available():
            return 'cpu'

        try:
            # Check GPU compute capability
            capability = torch.cuda.get_device_capability(0)
            major, minor = capability

            # PyTorch 2.0+ requires CUDA capability >= 7.0
            if major < 7:
                print(f"GPU detected (capability {major}.{minor}) but incompatible with PyTorch")
                print("Using CPU mode instead")
                return 'cpu'

            return 'cuda'
        except Exception as e:
            print(f"Error checking GPU: {e}")
            return 'cpu'

    def _update_progress(self, message: str = None, percent: float = None, detail_message: str = None, detail_percent: float = None):
        """Update progress via callback if provided."""
        if self.progress_callback:
            self.progress_callback(message, percent, detail_message, detail_percent)

    def _load_model(self):
        """Load Demucs model (lazy loading)."""
        if not self.use_demucs:
            return

        if self.model is None:
            self._update_progress("Loading Demucs model...", 0, "Downloading model if needed...", 0)
            try:
                from demucs.pretrained import get_model
                from demucs.apply import apply_model

                # Use htdemucs for good quality and reasonable speed (htdemucs_ft is 4x slower)
                self.model = get_model('htdemucs')
                self._update_progress("Loading Demucs model...", 5, "Moving model to device...", 50)
                self.model.to(self.device)
                self.model.eval()
                self._update_progress("Model loaded", 10, "Model ready", 100)
            except Exception as e:
                print(f"Failed to load Demucs model: {e}")
                self.use_demucs = False
                self.model = None

    def separate_vocals(self, mp3_path: str, output_dir: str) -> Tuple[str, str]:
        """
        Separate vocals from audio file using Demucs (if available).
        Falls back to using original audio if Demucs is not installed.

        Args:
            mp3_path: Path to input MP3 file
            output_dir: Directory to save separated audio files

        Returns:
            Tuple of (vocals_path, instrumental_path)
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # If Demucs is not available, use original audio
        if not self.use_demucs:
            return self._fallback_conversion(mp3_path, output_dir)

        # Try to use Demucs
        try:
            from demucs.apply import apply_model
            import numpy as np

            self._load_model()

            # If model failed to load, fall back
            if self.model is None:
                return self._fallback_conversion(mp3_path, output_dir)

            self._update_progress("Loading audio file...", 15, "Reading MP3 file...", 10)

            # Load audio using soundfile (more reliable for MP3)
            audio_data, sr = sf.read(mp3_path, dtype='float32')
            wav = torch.from_numpy(audio_data.T)  # Transpose to (channels, samples)

            # Ensure 2D tensor
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)

            # Demucs expects stereo audio at 44100 Hz
            if sr != 44100:
                self._update_progress("Resampling audio...", 20, "Converting to 44.1kHz...", 20)
                resampler = torchaudio.transforms.Resample(sr, 44100)
                wav = resampler(wav)
                sr = 44100

            # Ensure stereo
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)

            self._update_progress("Separating vocals (this may take a few minutes)...", 25, "Running Demucs AI model...", 0)

            # Apply model with progress capture
            wav = wav.to(self.device)
            with torch.no_grad():
                # Capture stderr to get tqdm progress bars
                progress_capture = ProgressCapture(
                    callback=self._update_progress,
                    original_stream=sys.stderr
                )
                with redirect_stderr(progress_capture):
                    sources = apply_model(
                        self.model,
                        wav.unsqueeze(0),
                        device=self.device,
                        shifts=1,
                        split=True,
                        overlap=0.25,
                        progress=True
                    )[0]

            self._update_progress("Extracting vocal tracks...", 80, "Isolating vocals and instrumentals...", 85)

            # Get source indices
            source_names = self.model.sources
            vocals_idx = source_names.index('vocals')

            # Extract vocals
            vocals = sources[vocals_idx].cpu()

            # Create instrumental by summing all non-vocal sources
            instrumental_indices = [i for i in range(len(source_names)) if i != vocals_idx]
            instrumental = sum(sources[i].cpu() for i in instrumental_indices)

            self._update_progress("Saving separated audio...", 90, "Writing vocals.wav and instrumental.wav...", 95)

            # Save files using soundfile (avoids lameenc dependency)
            vocals_path = os.path.join(output_dir, 'vocals.wav')
            instrumental_path = os.path.join(output_dir, 'instrumental.wav')

            # Convert to numpy and save with soundfile
            vocals_np = vocals.numpy().T  # Transpose back to (samples, channels)
            instrumental_np = instrumental.numpy().T

            sf.write(vocals_path, vocals_np, sr)
            sf.write(instrumental_path, instrumental_np, sr)

            self._update_progress("Vocal separation complete", 100, "Separation complete!", 100)

            self.isolated = True
            return vocals_path, instrumental_path

        except Exception as e:
            print(f"Demucs separation failed: {e}")
            print("Falling back to using original audio")
            return self._fallback_conversion(mp3_path, output_dir)

    def _fallback_conversion(self, mp3_path: str, output_dir: str) -> Tuple[str, str]:
        """
        Fallback method: just convert MP3 to WAV without separation.

        Args:
            mp3_path: Path to input MP3 file
            output_dir: Directory to save audio files

        Returns:
            Tuple of (vocals_path, instrumental_path) - both point to same file
        """
        self._update_progress("Converting audio (vocal separation not available)...", 20, "Reading MP3 file...", 20)

        # Load audio using soundfile (more reliable for MP3)
        audio_data, sr = sf.read(mp3_path, dtype='float32')

        # Convert to tensor
        wav = torch.from_numpy(audio_data.T)  # Transpose to (channels, samples)

        # Ensure 2D tensor
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        # Convert to 44100 Hz if needed
        if sr != 44100:
            self._update_progress("Resampling audio...", 50, "Converting to 44.1kHz...", 50)
            resampler = torchaudio.transforms.Resample(sr, 44100)
            wav = resampler(wav)
            sr = 44100

        # Ensure stereo
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        self._update_progress("Saving audio...", 80, "Writing audio files...", 80)

        # Save as vocals (original audio with all tracks)
        vocals_path = os.path.join(output_dir, 'vocals.wav')
        torchaudio.save(vocals_path, wav, sr)

        # When Demucs is not available, use original audio as "instrumental"
        # This means vocals will still be in the track, but it's better than silence
        instrumental_path = os.path.join(output_dir, 'instrumental.wav')
        torchaudio.save(instrumental_path, wav, sr)

        self._update_progress("Audio conversion complete", 100, "Conversion complete (no separation)", 100)
        print("WARNING: Vocal separation not available - karaoke video will contain vocals")
        print("For better quality, install Demucs (see INSTALL_DEMUCS.md)")

        return vocals_path, instrumental_path

    def cleanup(self):
        """Clean up model from memory."""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
