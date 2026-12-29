#!/usr/bin/env python3
"""Karaoke Maker - Main GUI Application."""

import os
import sys
import threading
import queue
from pathlib import Path
from typing import Optional, List, Dict
import customtkinter as ctk
from tkinter import filedialog, messagebox
import traceback

from audio_processor import VocalSeparator
from lyrics_handler import LyricsHandler
from alignment import LyricsAligner
from video_renderer import VideoRenderer, GRADIENT_PRESETS
from utils import extract_metadata, ensure_dir, sanitize_filename


# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class KaraokeMakerApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.title("Karaoke Maker")
        self.geometry("800x900")
        self.resizable(True, True)

        # State variables
        self.mp3_path = None
        self.lyrics_text = None
        self.gradient_preset = ctk.StringVar(value="blue_purple")
        self.background_image_path = None
        self.processing = False
        self.cancel_requested = False
        self.extracting_lyrics = False

        # Cache separated audio files to avoid re-processing
        self.cached_vocals_path = None
        self.cached_instrumental_path = None
        self.cache_temp_dir = None

        # Cache aligned lyrics with timestamps (for auto mode)
        self.cached_aligned_lyrics = None
        self.original_lyrics_text = None  # Track original to detect edits

        # Progress queue for thread communication
        self.progress_queue = queue.Queue()

        # Create UI
        self._create_ui()

        # Start progress monitoring
        self.after(100, self._check_progress_queue)

    def _create_ui(self):
        """Create the user interface."""
        # Main container
        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Title
        title_label = ctk.CTkLabel(
            main_frame,
            text="Karaoke Maker",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(pady=(0, 20))

        # File selection section
        self._create_file_section(main_frame)

        # Lyrics text area (always editable)
        self._create_lyrics_section(main_frame)

        # Background selection
        self._create_background_section(main_frame)

        # Action buttons
        self._create_action_buttons(main_frame)

        # Progress section
        self._create_progress_section(main_frame)

    def _create_file_section(self, parent):
        """Create file selection section."""
        file_frame = ctk.CTkFrame(parent)
        file_frame.pack(fill="x", pady=(0, 20))

        label = ctk.CTkLabel(
            file_frame,
            text="MP3 File",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        label.pack(anchor="w", padx=10, pady=(10, 5))

        # File display and browse button
        button_frame = ctk.CTkFrame(file_frame)
        button_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.file_label = ctk.CTkLabel(
            button_frame,
            text="No file selected",
            anchor="w"
        )
        self.file_label.pack(side="left", fill="x", expand=True, padx=(0, 10))

        browse_btn = ctk.CTkButton(
            button_frame,
            text="Browse",
            command=self._browse_file,
            width=100
        )
        browse_btn.pack(side="right")

    def _create_lyrics_section(self, parent):
        """Create lyrics text area."""
        lyrics_frame = ctk.CTkFrame(parent)
        lyrics_frame.pack(fill="both", expand=True, pady=(0, 20))

        header_frame = ctk.CTkFrame(lyrics_frame)
        header_frame.pack(fill="x", padx=10, pady=(10, 5))

        label = ctk.CTkLabel(
            header_frame,
            text="Lyrics (AI auto-transcribed)",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        label.pack(side="left", anchor="w")

        self.reload_lyrics_btn = ctk.CTkButton(
            header_frame,
            text="Reload Lyrics",
            command=self._reload_lyrics,
            width=120,
            state="disabled"
        )
        self.reload_lyrics_btn.pack(side="right", padx=(10, 0))

        self.lyrics_status_label = ctk.CTkLabel(
            header_frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lyrics_status_label.pack(side="right")

        self.lyrics_textbox = ctk.CTkTextbox(
            lyrics_frame,
            height=200,
            wrap="word"
        )
        self.lyrics_textbox.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.lyrics_textbox.insert("1.0", "Select an MP3 file to auto-extract lyrics...")

    def _create_background_section(self, parent):
        """Create background selection section."""
        bg_frame = ctk.CTkFrame(parent)
        bg_frame.pack(fill="x", pady=(0, 20))

        label = ctk.CTkLabel(
            bg_frame,
            text="Background",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        label.pack(anchor="w", padx=10, pady=(10, 5))

        controls_frame = ctk.CTkFrame(bg_frame)
        controls_frame.pack(fill="x", padx=10, pady=(0, 10))

        # Gradient preset dropdown
        preset_label = ctk.CTkLabel(controls_frame, text="Gradient:")
        preset_label.pack(side="left", padx=(0, 10))

        gradient_menu = ctk.CTkOptionMenu(
            controls_frame,
            variable=self.gradient_preset,
            values=list(GRADIENT_PRESETS.keys()),
            width=150
        )
        gradient_menu.pack(side="left", padx=(0, 20))

        # Custom image button
        custom_btn = ctk.CTkButton(
            controls_frame,
            text="Custom Image",
            command=self._browse_background,
            width=120
        )
        custom_btn.pack(side="left")

        self.bg_image_label = ctk.CTkLabel(controls_frame, text="")
        self.bg_image_label.pack(side="left", padx=10)

    def _create_action_buttons(self, parent):
        """Create action buttons."""
        button_frame = ctk.CTkFrame(parent)
        button_frame.pack(fill="x", pady=(0, 20))

        self.generate_btn = ctk.CTkButton(
            button_frame,
            text="Generate Karaoke Video",
            command=self._generate_karaoke,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled"
        )
        self.generate_btn.pack(side="left", fill="x", expand=True, padx=(10, 5))

        self.cancel_btn = ctk.CTkButton(
            button_frame,
            text="Cancel",
            command=self._cancel_processing,
            height=40,
            state="disabled"
        )
        self.cancel_btn.pack(side="right", padx=(5, 10))

    def _create_progress_section(self, parent):
        """Create progress display section."""
        progress_frame = ctk.CTkFrame(parent)
        progress_frame.pack(fill="x")

        # Detail progress (sub-steps like transcription, frame rendering)
        self.detail_progress_label = ctk.CTkLabel(
            progress_frame,
            text="",
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.detail_progress_label.pack(fill="x", padx=10, pady=(10, 2))

        self.detail_progress_bar = ctk.CTkProgressBar(progress_frame)
        self.detail_progress_bar.pack(fill="x", padx=10, pady=(0, 10))
        self.detail_progress_bar.set(0)

        # Main progress (overall step)
        self.progress_label = ctk.CTkLabel(
            progress_frame,
            text="Ready",
            anchor="w",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.progress_label.pack(fill="x", padx=10, pady=(5, 5))

        self.progress_bar = ctk.CTkProgressBar(progress_frame)
        self.progress_bar.pack(fill="x", padx=10, pady=(0, 10))
        self.progress_bar.set(0)

    def _browse_file(self):
        """Open file browser for MP3 selection."""
        filename = filedialog.askopenfilename(
            title="Select MP3 File",
            filetypes=[("MP3 files", "*.mp3"), ("All files", "*.*")]
        )

        if filename:
            # Clear previous cache if selecting a different file
            if filename != self.mp3_path:
                self._clear_audio_cache()

            self.mp3_path = filename
            self.file_label.configure(text=os.path.basename(filename))
            self.reload_lyrics_btn.configure(state="normal")

            # Automatically extract lyrics in background
            self._auto_extract_lyrics()

    def _browse_background(self):
        """Open file browser for background image."""
        filename = filedialog.askopenfilename(
            title="Select Background Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg"),
                ("All files", "*.*")
            ]
        )

        if filename:
            self.background_image_path = filename
            self.bg_image_label.configure(text=os.path.basename(filename))

    def _parse_lyrics_with_timestamps(self, lyrics_text: str) -> Optional[List[Dict[str, any]]]:
        """
        Parse lyrics text that contains timestamps in format: [start-end] word

        Args:
            lyrics_text: Text with format "[0.00-0.50] word" per line

        Returns:
            List of word dicts with 'word', 'start', 'end' keys, or None if not timestamped
        """
        import re

        # Pattern to match: [start-end] word
        pattern = r'\[(\d+\.?\d*)-(\d+\.?\d*)\]\s*(.+)'

        aligned_lyrics = []
        for line in lyrics_text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue

            match = re.match(pattern, line)
            if match:
                start = float(match.group(1))
                end = float(match.group(2))
                word = match.group(3).strip()

                aligned_lyrics.append({
                    'word': word,
                    'start': start,
                    'end': end
                })
            else:
                # Not in timestamp format, return None to indicate re-alignment needed
                return None

        return aligned_lyrics if aligned_lyrics else None

    def _clear_audio_cache(self):
        """Clear cached separated audio files and aligned lyrics."""
        if self.cache_temp_dir and os.path.exists(self.cache_temp_dir):
            import shutil
            shutil.rmtree(self.cache_temp_dir, ignore_errors=True)

        self.cached_vocals_path = None
        self.cached_instrumental_path = None
        self.cache_temp_dir = None
        self.cached_aligned_lyrics = None
        self.original_lyrics_text = None

    def _reload_lyrics(self):
        """Reload lyrics using auto-transcription."""
        if not self.mp3_path:
            return

        # Confirm if there's already content
        current_lyrics = self.lyrics_textbox.get("1.0", "end").strip()
        if current_lyrics and current_lyrics != "Select an MP3 file to auto-extract lyrics...":
            if not messagebox.askyesno(
                "Reload Lyrics",
                "This will replace your current lyrics. Continue?"
            ):
                return

        self._auto_extract_lyrics()

    def _auto_extract_lyrics(self):
        """Automatically extract lyrics using AI transcription."""
        if not self.mp3_path or self.extracting_lyrics:
            return

        # Start extraction in background thread
        self.extracting_lyrics = True
        self.reload_lyrics_btn.configure(state="disabled")
        self.lyrics_textbox.delete("1.0", "end")
        self.lyrics_textbox.insert("1.0", "Extracting lyrics, please wait...")
        self.lyrics_status_label.configure(text="Extracting...")

        def extract_thread():
            try:
                # Auto-transcribe with Whisper
                self._update_progress("Transcribing lyrics with AI...", 0)
                handler = LyricsHandler(progress_callback=self._update_progress)

                # Separate vocals for better transcription and cache for later use
                import tempfile
                if not self.cache_temp_dir:
                    self.cache_temp_dir = tempfile.mkdtemp(prefix="karaoke_cache_")

                separator = VocalSeparator(progress_callback=self._update_progress)
                vocals_path, instrumental_path = separator.separate_vocals(
                    self.mp3_path,
                    self.cache_temp_dir
                )
                separator.cleanup()

                # Cache the separated files
                self.cached_vocals_path = vocals_path
                self.cached_instrumental_path = instrumental_path

                # Transcribe to get text with timestamps (cache for later use)
                aligned_lyrics = handler.transcribe_with_timestamps(vocals_path)

                # Cache the aligned lyrics so we don't need to transcribe again
                self.cached_aligned_lyrics = aligned_lyrics

                # Format lyrics with timestamps for editing
                # Format: [start-end] word
                lines = []
                for word_info in aligned_lyrics:
                    start = word_info['start']
                    end = word_info['end']
                    word = word_info['word']
                    lines.append(f"[{start:.2f}-{end:.2f}] {word}")
                lyrics_text = "\n".join(lines)

                handler.cleanup()

                # Update UI with extracted lyrics
                if lyrics_text:
                    # Store original text to detect edits later
                    self.original_lyrics_text = lyrics_text

                    self.after(0, lambda: self.lyrics_textbox.delete("1.0", "end"))
                    self.after(0, lambda: self.lyrics_textbox.insert("1.0", lyrics_text))
                    self.after(0, lambda: self.lyrics_status_label.configure(
                        text="Editable with timestamps - timing preserved when editing words"
                    ))
                    self.after(0, lambda: self.generate_btn.configure(state="normal"))
                    self._update_progress("Lyrics extracted successfully", 100)
                else:
                    raise ValueError("No lyrics extracted")

            except Exception as e:
                error_msg = str(e)
                self.after(0, lambda: self.lyrics_textbox.delete("1.0", "end"))
                self.after(0, lambda: self.lyrics_textbox.insert("1.0", f"Failed to extract lyrics:\n{error_msg}\n\nPlease reload to try again."))
                self.after(0, lambda: self.lyrics_status_label.configure(text="Extraction failed"))
                self._update_progress(f"Extraction failed: {error_msg}", 0)

            finally:
                self.extracting_lyrics = False
                self.after(0, lambda: self.reload_lyrics_btn.configure(state="normal"))

        thread = threading.Thread(target=extract_thread, daemon=True)
        thread.start()

    def _update_progress(self, message: str, percent: float, detail_message: str = None, detail_percent: float = None):
        """
        Update progress (thread-safe via queue).

        Args:
            message: Main progress message
            percent: Main progress percentage (0-100)
            detail_message: Optional detailed progress message
            detail_percent: Optional detailed progress percentage (0-100)
        """
        self.progress_queue.put((message, percent, detail_message, detail_percent))

    def _check_progress_queue(self):
        """Check progress queue and update UI."""
        try:
            while True:
                item = self.progress_queue.get_nowait()
                message, percent, detail_message, detail_percent = item

                # Update main progress if provided
                if message is not None:
                    self.progress_label.configure(text=message)
                if percent is not None:
                    self.progress_bar.set(percent / 100.0)

                # Update detail progress if provided
                if detail_message is not None:
                    self.detail_progress_label.configure(text=detail_message)
                if detail_percent is not None:
                    self.detail_progress_bar.set(detail_percent / 100.0)
        except queue.Empty:
            pass

        # Schedule next check
        self.after(100, self._check_progress_queue)

    def _generate_karaoke(self):
        """Start karaoke video generation."""
        if not self.mp3_path:
            messagebox.showwarning("No File", "Please select an MP3 file first.")
            return

        # Check if lyrics are available
        lyrics_text = self.lyrics_textbox.get("1.0", "end").strip()
        placeholder_texts = [
            "Select an MP3 file to auto-extract lyrics...",
            "Extracting lyrics, please wait..."
        ]

        if not lyrics_text or lyrics_text in placeholder_texts or lyrics_text.startswith("Failed to extract"):
            messagebox.showwarning(
                "No Lyrics",
                "Please wait for lyrics to extract or click 'Reload Lyrics'."
            )
            return

        # Don't allow generation while extracting
        if self.extracting_lyrics:
            messagebox.showwarning(
                "Please Wait",
                "Lyrics are still being extracted. Please wait a moment."
            )
            return

        # Ask for output location
        default_name = os.path.splitext(os.path.basename(self.mp3_path))[0]
        default_name = sanitize_filename(default_name) + "_karaoke.mp4"

        output_path = filedialog.asksaveasfilename(
            title="Save Karaoke Video",
            defaultextension=".mp4",
            initialfile=default_name,
            filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")]
        )

        if not output_path:
            return

        # Disable generate button, enable cancel
        self.generate_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.processing = True
        self.cancel_requested = False

        # Run processing in thread
        thread = threading.Thread(
            target=self._process_karaoke,
            args=(output_path,),
            daemon=True
        )
        thread.start()

    def _process_karaoke(self, output_path: str):
        """Process karaoke video in background thread."""
        temp_dir = None

        try:
            # Step 1: Get separated vocals (use cache if available)
            if self.cancel_requested:
                return

            # Check if we have cached separated vocals
            if self.cached_vocals_path and self.cached_instrumental_path:
                if os.path.exists(self.cached_vocals_path) and os.path.exists(self.cached_instrumental_path):
                    self._update_progress("Using cached separated vocals...", 10)
                    vocals_path = self.cached_vocals_path
                    instrumental_path = self.cached_instrumental_path
                else:
                    # Cache files were deleted, re-separate
                    self._update_progress("Separating vocals...", 0)
                    import tempfile
                    temp_dir = tempfile.mkdtemp(prefix="karaoke_")
                    separator = VocalSeparator(progress_callback=self._update_progress)
                    vocals_path, instrumental_path = separator.separate_vocals(
                        self.mp3_path,
                        temp_dir
                    )
                    separator.cleanup()
            else:
                # No cache, separate now
                self._update_progress("Separating vocals...", 0)
                import tempfile
                temp_dir = tempfile.mkdtemp(prefix="karaoke_")
                separator = VocalSeparator(progress_callback=self._update_progress)
                vocals_path, instrumental_path = separator.separate_vocals(
                    self.mp3_path,
                    temp_dir
                )
                separator.cleanup()

            # Step 2: Get aligned lyrics
            if self.cancel_requested:
                return

            # Get current lyrics from textbox
            lyrics_text = self.lyrics_textbox.get("1.0", "end").strip()

            if not lyrics_text:
                raise ValueError("No lyrics available for alignment")

            # Try to parse timestamps from the lyrics text first
            # This preserves user edits to the words while keeping original timing
            aligned_lyrics = self._parse_lyrics_with_timestamps(lyrics_text)

            if aligned_lyrics:
                # Successfully parsed timestamps, use them directly
                self._update_progress("Using edited lyrics with preserved timestamps...", 30)
            else:
                # No timestamps in text, need to align
                # Check if we can use cached aligned lyrics (exact match)
                def normalize_text(text):
                    """Normalize text for comparison (remove extra whitespace)."""
                    return " ".join(text.split())

                if (self.cached_aligned_lyrics and
                    self.original_lyrics_text and
                    normalize_text(lyrics_text) == normalize_text(self.original_lyrics_text)):
                    # Lyrics unchanged, use cached alignment
                    self._update_progress("Using cached alignment...", 30)
                    aligned_lyrics = self.cached_aligned_lyrics
                else:
                    # Need to align lyrics to audio
                    self._update_progress("Aligning lyrics to audio...", 0)

                    aligner = LyricsAligner(progress_callback=self._update_progress)
                    aligned_lyrics = aligner.align_lyrics_to_audio(
                        lyrics_text,
                        vocals_path
                    )
                    aligner.cleanup()

            # Step 3: Render video
            if self.cancel_requested:
                return

            if not aligned_lyrics:
                raise ValueError("No lyrics available for video generation")

            self._update_progress("Rendering karaoke video...", 0)

            renderer = VideoRenderer(progress_callback=self._update_progress)

            # Get background settings
            gradient_colors = GRADIENT_PRESETS.get(self.gradient_preset.get())

            # Use instrumental track (no vocals) for karaoke video
            renderer.generate_karaoke_video(
                instrumental_path,  # Use instrumental, not original MP3!
                aligned_lyrics,
                output_path,
                background_image=self.background_image_path,
                gradient_colors=gradient_colors
            )

            self._update_progress("Karaoke video created successfully!", 100)

            # Show success message
            self.after(0, lambda: messagebox.showinfo(
                "Success",
                f"Karaoke video created:\n{output_path}"
            ))

        except Exception as e:
            error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
            error_display = f"Failed to create karaoke video:\n{str(e)}"
            print(error_msg)
            self._update_progress(f"Error: {str(e)}", 0)
            self.after(0, lambda msg=error_display: messagebox.showerror(
                "Error",
                msg
            ))

        finally:
            # Clean up
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

            # Re-enable buttons
            self.after(0, lambda: self.generate_btn.configure(state="normal"))
            self.after(0, lambda: self.cancel_btn.configure(state="disabled"))
            self.processing = False

    def _cancel_processing(self):
        """Request cancellation of current processing."""
        self.cancel_requested = True
        self._update_progress("Cancelling...", 0)

    def destroy(self):
        """Clean up before closing."""
        self._clear_audio_cache()
        super().destroy()


def main():
    """Main entry point."""
    app = KaraokeMakerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
