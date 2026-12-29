#!/usr/bin/env python3
"""Karaoke Maker - Main GUI Application."""

import os
import sys
import threading
import queue
import customtkinter as ctk
from tkinter import filedialog, messagebox
import traceback

from audio_processor import VocalSeparator
from lyrics_handler import LyricsHandler
from alignment import LyricsAligner, match_to_transcription
from lyrics_text import format_timestamped_lyrics, parse_reference_lyrics, parse_timestamped_lyrics
from video_renderer import VideoRenderer, GRADIENT_PRESETS
from utils import extract_metadata, sanitize_filename

LYRICS_PLACEHOLDER = "Select an MP3 file to auto-extract lyrics..."
REFERENCE_HINT = (
    "Paste the song's lyrics with their line breaks. Headings like [Verse] or "
    "Chorus x2 are ignored. When present, these lines are synced to the vocals "
    "and used instead of the transcription."
)


# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class KaraokeMakerApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.title("Karaoke Maker")
        self.geometry("1150x900")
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
        self.cached_vocals_isolated = False  # True when Demucs actually separated the vocals
        self.cache_temp_dir = None

        # Whisper transcription (word timestamps) and the last alignment result
        self.cached_transcript = None
        self.cached_alignment = None  # (cache key, aligned words)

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
        """Create the transcription and reference lyrics panes, side by side."""
        panes = ctk.CTkFrame(parent, fg_color="transparent")
        panes.pack(fill="both", expand=True, pady=(0, 20))
        panes.grid_columnconfigure((0, 1), weight=1, uniform="lyrics")
        panes.grid_rowconfigure(0, weight=1)

        lyrics_frame = ctk.CTkFrame(panes)
        lyrics_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._create_reference_pane(panes)

        header_frame = ctk.CTkFrame(lyrics_frame)
        header_frame.pack(fill="x", padx=10, pady=(10, 5))

        label = ctk.CTkLabel(
            header_frame,
            text="Transcribed lyrics (AI)",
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
        self.lyrics_textbox.insert("1.0", LYRICS_PLACEHOLDER)

    def _create_reference_pane(self, parent):
        """Create the optional reference lyrics pane."""
        frame = ctk.CTkFrame(parent)
        frame.grid(row=0, column=1, sticky="nsew")

        header = ctk.CTkFrame(frame)
        header.pack(fill="x", padx=10, pady=(10, 5))
        ctk.CTkLabel(
            header,
            text="Reference lyrics (optional)",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(side="left", anchor="w")
        ctk.CTkButton(
            header,
            text="Clear",
            width=70,
            command=lambda: self.reference_textbox.delete("1.0", "end")
        ).pack(side="right")

        hint = ctk.CTkLabel(
            frame,
            text=REFERENCE_HINT,
            font=ctk.CTkFont(size=11),
            text_color="gray",
            justify="left",
            anchor="w",
            wraplength=480
        )
        hint.pack(fill="x", padx=10, pady=(0, 5))

        self.reference_textbox = ctk.CTkTextbox(frame, height=200, wrap="word")
        self.reference_textbox.pack(fill="both", expand=True, padx=10, pady=(0, 10))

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

    def _clear_audio_cache(self):
        """Clear cached separated audio files and aligned lyrics."""
        if self.cache_temp_dir and os.path.exists(self.cache_temp_dir):
            import shutil
            shutil.rmtree(self.cache_temp_dir, ignore_errors=True)

        self.cached_vocals_path = None
        self.cached_instrumental_path = None
        self.cached_vocals_isolated = False
        self.cache_temp_dir = None
        self.cached_transcript = None
        self.cached_alignment = None

    def _reload_lyrics(self):
        """Reload lyrics using auto-transcription."""
        if not self.mp3_path:
            return

        # Confirm if there's already content
        current_lyrics = self.lyrics_textbox.get("1.0", "end").strip()
        if current_lyrics and current_lyrics != LYRICS_PLACEHOLDER:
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

        def show_lyrics(text, status):
            def update():
                self.lyrics_textbox.delete("1.0", "end")
                self.lyrics_textbox.insert("1.0", text)
                self.lyrics_status_label.configure(text=status)
            self.after(0, update)

        def extract_thread():
            try:
                try:
                    # Whisper transcribes the original mix: on test songs it was clearly
                    # more accurate than on Demucs-separated vocals (separation artifacts)
                    self._update_progress("Transcribing lyrics with AI...", 0)
                    handler = LyricsHandler(progress_callback=self._update_progress)
                    transcript = handler.transcribe_with_timestamps(self.mp3_path)
                    handler.cleanup()
                    self.cached_transcript = transcript
                    self.cached_alignment = None

                    # "[start-end] word" per line, blank line between lyric lines
                    lyrics_text = format_timestamped_lyrics(transcript)
                    if not lyrics_text:
                        raise ValueError("No lyrics extracted")
                    show_lyrics(lyrics_text, "Editable - blank lines separate lyric lines")
                    self._update_progress("Lyrics extracted successfully", 100)
                except Exception as e:
                    show_lyrics(f"Failed to extract lyrics:\n{e}\n\nPlease reload to try again.",
                                "Extraction failed")
                    self._update_progress(f"Extraction failed: {e}", 0)

                try:
                    # Separated vocals (for timing alignment) and instrumental (backing
                    # track); the lyrics are already editable while this runs
                    self._ensure_separated_audio()
                    self._update_progress("Ready to generate", 100)
                except Exception as e:
                    self._update_progress(f"Vocal separation failed: {e}", 0)
            finally:
                self.extracting_lyrics = False

                def enable_buttons():
                    self.reload_lyrics_btn.configure(state="normal")
                    # Reference lyrics can still be used if transcription failed
                    self.generate_btn.configure(state="normal")
                self.after(0, enable_buttons)

        thread = threading.Thread(target=extract_thread, daemon=True)
        thread.start()

    def _ensure_separated_audio(self):
        """Separate vocals/instrumental once per file and cache the result."""
        if (self.cached_vocals_path and self.cached_instrumental_path
                and os.path.exists(self.cached_vocals_path)
                and os.path.exists(self.cached_instrumental_path)):
            return
        import tempfile
        if not self.cache_temp_dir or not os.path.exists(self.cache_temp_dir):
            self.cache_temp_dir = tempfile.mkdtemp(prefix="karaoke_cache_")
        self._update_progress("Separating vocals...", 0)
        separator = VocalSeparator(progress_callback=self._update_progress)
        vocals_path, instrumental_path = separator.separate_vocals(self.mp3_path, self.cache_temp_dir)
        separator.cleanup()
        self.cached_vocals_path = vocals_path
        self.cached_instrumental_path = instrumental_path
        self.cached_vocals_isolated = separator.isolated
        self.cached_alignment = None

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

        # Don't allow generation while extracting
        if self.extracting_lyrics:
            messagebox.showwarning(
                "Please Wait",
                "Lyrics are still being extracted. Please wait a moment."
            )
            return

        # Read both panes here, on the UI thread
        lyrics_text = self.lyrics_textbox.get("1.0", "end").strip()
        reference_text = self.reference_textbox.get("1.0", "end").strip()
        transcription_usable = bool(lyrics_text) and lyrics_text != LYRICS_PLACEHOLDER \
            and not lyrics_text.startswith("Failed to extract")

        if not parse_reference_lyrics(reference_text) and not transcription_usable:
            messagebox.showwarning(
                "No Lyrics",
                "Paste reference lyrics, or click 'Reload Lyrics' to transcribe the song."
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
            args=(output_path, lyrics_text if transcription_usable else "", reference_text),
            daemon=True
        )
        thread.start()

    def _align_lyrics(self, lyrics_text: str, reference_text: str):
        """
        Produce word timings for the video.

        Reference lyrics (if any) are synced to the vocals; otherwise the
        transcription pane's words are refined to character-level timing.
        Plain text (no timestamps) in the transcription pane is treated as
        reference lyrics.
        """
        reference_lines = parse_reference_lyrics(reference_text)
        timed_words = None
        if not reference_lines:
            timed_words = parse_timestamped_lyrics(lyrics_text)
            if timed_words is None:
                reference_lines = parse_reference_lyrics(lyrics_text)
        if not reference_lines and not timed_words:
            raise ValueError("No lyrics available for alignment")

        if reference_lines:
            key = ("reference", tuple(tuple(line) for line in reference_lines))
        else:
            key = ("transcription", tuple((w["word"], w["start"], w["end"], w["line"]) for w in timed_words))
        if self.cached_alignment and self.cached_alignment[0] == key:
            self._update_progress("Using cached alignment...", 30)
            return self.cached_alignment[1]

        if reference_lines and not self.cached_transcript:
            # Rough positions for the reference lines come from a transcription
            self._update_progress("Transcribing vocals to locate the lyrics...", 0)
            handler = LyricsHandler(progress_callback=self._update_progress)
            try:
                self.cached_transcript = handler.transcribe_with_timestamps(self.mp3_path)
            except Exception as e:
                print(f"Transcription failed, aligning without it: {e}")
            finally:
                handler.cleanup()

        aligner = LyricsAligner(progress_callback=self._update_progress)
        try:
            if reference_lines:
                self._update_progress("Syncing reference lyrics to the vocals...", 0)
                aligned = aligner.align_reference_lyrics(
                    reference_lines,
                    self.cached_vocals_path,
                    vocals_isolated=self.cached_vocals_isolated,
                    transcript=self.cached_transcript,
                )
            else:
                self._update_progress("Refining word timing...", 0)
                aligned = aligner.refine_word_timings(
                    timed_words,
                    self.cached_vocals_path,
                    vocals_isolated=self.cached_vocals_isolated,
                )
        except Exception as e:
            # Alignment model unavailable (e.g. offline on first run): degrade gracefully
            print(f"Character-level alignment failed: {e}\n{traceback.format_exc()}")
            if reference_lines and self.cached_transcript:
                self._update_progress("Alignment model unavailable - matching lyrics to transcription", 30)
                aligned = match_to_transcription(reference_lines, self.cached_transcript)
            elif timed_words:
                self._update_progress("Alignment model unavailable - using transcription timing", 30)
                aligned = timed_words
            else:
                raise
        finally:
            aligner.cleanup()

        self.cached_alignment = (key, aligned)
        if reference_lines:
            self._show_synced_lyrics(aligned)
        return aligned

    def _show_synced_lyrics(self, aligned):
        """
        Put synced reference lyrics in the transcription pane so the user can
        check where each line landed (repeated sections can be ambiguous) and
        correct the timestamps if needed.
        """
        text = format_timestamped_lyrics(aligned)

        def update():
            self.lyrics_textbox.delete("1.0", "end")
            self.lyrics_textbox.insert("1.0", text)
            self.lyrics_status_label.configure(
                text="Synced lyrics - to fix, edit times & clear reference"
            )
        self.after(0, update)

    def _process_karaoke(self, output_path: str, lyrics_text: str, reference_text: str):
        """Process karaoke video in background thread."""
        try:
            # Step 1: separated vocals / instrumental (cached per file)
            if self.cancel_requested:
                return
            self._ensure_separated_audio()

            # Step 2: word timings
            if self.cancel_requested:
                return
            aligned_lyrics = self._align_lyrics(lyrics_text, reference_text)
            if not aligned_lyrics:
                raise ValueError("No lyrics available for video generation")

            # Step 3: render video
            if self.cancel_requested:
                return
            self._update_progress("Rendering karaoke video...", 0)

            renderer = VideoRenderer(progress_callback=self._update_progress)
            gradient_colors = GRADIENT_PRESETS.get(self.gradient_preset.get())
            artist, title = extract_metadata(self.mp3_path)
            if not title:
                title = os.path.splitext(os.path.basename(self.mp3_path))[0]

            # Use instrumental track (no vocals) for karaoke video
            renderer.generate_karaoke_video(
                self.cached_instrumental_path,
                aligned_lyrics,
                output_path,
                background_image=self.background_image_path,
                gradient_colors=gradient_colors,
                title=title,
                artist=artist,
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
