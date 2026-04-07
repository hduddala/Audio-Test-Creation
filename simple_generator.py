#!/usr/bin/env python3
"""
Digital Twin Audio Generator - Version 2.1
Supports: Gunshots, Bird Calls, or Both

Usage:
    python simple_generator.py

Requirements:
    pip install numpy scipy pydub

Note: pydub requires ffmpeg for MP3 support
    - Mac: brew install ffmpeg
    - Windows: Download from ffmpeg.org
    - Linux: sudo apt install ffmpeg
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import os
import json
import random
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, List
import numpy as np
from scipy.io import wavfile
from scipy import signal

# Try to import pydub for MP3 support
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

SAMPLE_RATE = 44100
SCRIPT_DIR = Path(__file__).parent.resolve()
DATA_DIR = SCRIPT_DIR / "Data"
BIRDCALLS_DIR = DATA_DIR / "BirdCalls"
DEFAULT_OUTPUT_DIR = Path.home() / "Desktop"

# Gunshot folder patterns - looks for folders ending with "_Zoom"
GUNSHOT_FOLDER_PATTERN = "_Zoom"


# ============================================================================
# AUDIO ENGINE
# ============================================================================

class AudioClip:
    """Represents a single audio clip (gunshot or bird call)."""
    
    def __init__(self, filepath: Path, clip_type: str, category: str):
        self.filepath = filepath
        self.clip_type = clip_type  # "GUNSHOT" or "BIRD"
        self.category = category    # e.g., "Glock9" or "Scarlet_Macaw"
        self.name = filepath.stem
        self.audio_data = None
        self.duration_seconds = 0
    
    def load(self, target_sample_rate: int = SAMPLE_RATE) -> bool:
        """Load and preprocess the audio clip. Handles WAV and MP3."""
        try:
            filepath_str = str(self.filepath).lower()
            
            # Handle MP3 files
            if filepath_str.endswith('.mp3'):
                if not PYDUB_AVAILABLE:
                    print(f"    Skipping MP3 (pydub not available): {self.name}")
                    return False
                
                # Load MP3 with pydub
                audio = AudioSegment.from_mp3(self.filepath)
                
                # Convert to numpy array
                samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
                
                # Normalize based on sample width
                max_val = float(2 ** (audio.sample_width * 8 - 1))
                samples = samples / max_val
                
                # Handle stereo -> mono
                if audio.channels == 2:
                    samples = samples.reshape((-1, 2)).mean(axis=1)
                
                sample_rate = audio.frame_rate
                data = samples
                
            else:
                # Load WAV file
                sample_rate, data = wavfile.read(self.filepath)
                
                # Convert to float
                if data.dtype == np.int16:
                    data = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    data = data.astype(np.float32) / 2147483648.0
                elif data.dtype == np.uint8:
                    data = (data.astype(np.float32) - 128) / 128.0
                else:
                    data = data.astype(np.float32)
                
                # Stereo to mono
                if len(data.shape) > 1:
                    data = np.mean(data, axis=1)
            
            # Resample if needed
            if sample_rate != target_sample_rate:
                num_samples = int(len(data) * target_sample_rate / sample_rate)
                data = signal.resample(data, num_samples)
            
            self.audio_data = data
            self.duration_seconds = len(data) / target_sample_rate
            return True
            
        except Exception as e:
            print(f"    Error loading {self.name}: {e}")
            return False


def find_gunshot_folders() -> List[Path]:
    """Find gunshot folders - looks for *_Zoom folders in Data/ or Data/Gunshots/"""
    gunshot_folders = []
    
    # Check Data/Gunshots/ first
    gunshots_subdir = DATA_DIR / "Gunshots"
    if gunshots_subdir.exists():
        for folder in gunshots_subdir.iterdir():
            if folder.is_dir() and GUNSHOT_FOLDER_PATTERN in folder.name:
                gunshot_folders.append(folder)
    
    # Also check directly in Data/ for *_Zoom folders
    if DATA_DIR.exists():
        for folder in DATA_DIR.iterdir():
            if folder.is_dir() and GUNSHOT_FOLDER_PATTERN in folder.name:
                if folder not in gunshot_folders:
                    gunshot_folders.append(folder)
    
    return sorted(gunshot_folders)


def convert_mp3_to_wav(directory: Path, log_fn=None) -> int:
    """Convert all MP3 files in directory (recursively) to WAV. Skips if WAV already exists.
    Returns the number of files converted."""
    if not PYDUB_AVAILABLE:
        if log_fn:
            log_fn("  Cannot convert MP3s: pydub not installed")
        return 0

    converted = 0
    mp3_files = list(directory.rglob("*.mp3")) + list(directory.rglob("*.MP3"))

    for mp3_path in mp3_files:
        wav_path = mp3_path.with_suffix(".wav")
        if wav_path.exists():
            continue
        try:
            audio = AudioSegment.from_mp3(mp3_path)
            audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
            audio.export(wav_path, format="wav")
            converted += 1
            if log_fn:
                log_fn(f"  Converted: {mp3_path.name} -> {wav_path.name}")
        except Exception as e:
            if log_fn:
                log_fn(f"  Failed to convert {mp3_path.name}: {e}")

    return converted


def find_bird_folders() -> List[Path]:
    """Find bird call folders in Data/BirdCalls/"""
    bird_folders = []
    
    if BIRDCALLS_DIR.exists():
        for folder in BIRDCALLS_DIR.iterdir():
            if folder.is_dir():
                audio_files = (list(folder.glob("*.wav")) + 
                              list(folder.glob("*.WAV")) +
                              list(folder.glob("*.mp3")) +
                              list(folder.glob("*.MP3")))
                if audio_files:
                    bird_folders.append(folder)
    
    return sorted(bird_folders)


class AudioGenerator:
    """Main audio generation engine."""
    
    def __init__(self, progress_callback: Callable = None):
        self.progress_callback = progress_callback or (lambda msg, pct: None)
        self.gunshot_clips = []
        self.bird_clips = []
        self.events = []
    
    def log(self, message: str):
        print(message)
        self.progress_callback(message, None)
    
    def update_progress(self, value: float):
        self.progress_callback(None, value)
    
    def load_clips(self, mode: str) -> tuple:
        """Load clips based on mode. Returns (gunshot_count, bird_count)."""
        
        self.gunshot_clips = []
        self.bird_clips = []
        
        # Load gunshots if needed
        if mode in ["gunshots", "both"]:
            gunshot_folders = find_gunshot_folders()
            
            if gunshot_folders:
                self.log("Loading gunshot clips...")
                for category_dir in gunshot_folders:
                    # Extract category name (remove _Zoom suffix)
                    category = category_dir.name.replace("_Zoom", "")
                    
                    wav_files = list(category_dir.glob("*.wav")) + list(category_dir.glob("*.WAV"))
                    
                    if wav_files:
                        # Load up to 5 random clips per category
                        selected = random.sample(wav_files, min(5, len(wav_files)))
                        for wav_file in selected:
                            clip = AudioClip(wav_file, "GUNSHOT", category)
                            if clip.load():
                                self.gunshot_clips.append(clip)
                
                self.log(f"  Loaded {len(self.gunshot_clips)} gunshot clips from {len(gunshot_folders)} categories")
            else:
                self.log("  No gunshot folders found (*_Zoom folders)")
        
        # Load bird calls if needed
        if mode in ["birds", "both"]:
            bird_folders = find_bird_folders()
            
            if bird_folders:
                # Convert any MP3 files to WAV first
                self.log("Checking for MP3 files to convert...")
                total_converted = convert_mp3_to_wav(BIRDCALLS_DIR, log_fn=self.log)
                if total_converted > 0:
                    self.log(f"  Converted {total_converted} MP3 file(s) to WAV")
                else:
                    self.log("  All files already in WAV format")
                
                self.log("Loading bird call clips...")
                for category_dir in bird_folders:
                    category = category_dir.name.replace("_", " ")
                    
                    wav_files = list(category_dir.glob("*.wav")) + list(category_dir.glob("*.WAV"))
                    
                    if wav_files:
                        selected = random.sample(wav_files, min(5, len(wav_files)))
                        for wav_file in selected:
                            clip = AudioClip(wav_file, "BIRD", category)
                            if clip.load():
                                self.bird_clips.append(clip)
                                self.log(f"    Loaded: {clip.name} ({clip.duration_seconds:.1f}s)")
                
                self.log(f"  Loaded {len(self.bird_clips)} bird clips from {len(bird_folders)} species")
            else:
                self.log(f"  No bird call folders found in {BIRDCALLS_DIR}")
        
        return len(self.gunshot_clips), len(self.bird_clips)
    
    def generate(self, duration_hours: float, gunshot_rate: float, bird_rate: float,
                 mode: str, num_nodes: int, output_dir: Path) -> list:
        """Generate audio files for all nodes."""
        
        results = []
        
        for node_num in range(1, num_nodes + 1):
            node_id = f"{node_num:03d}"
            self.log(f"\n--- Generating Node {node_id} of {num_nodes} ---")
            
            result = self._generate_single_node(
                duration_hours, gunshot_rate, bird_rate, mode, node_id, output_dir
            )
            results.append(result)
        
        return results
    
    def _generate_single_node(self, duration_hours: float, gunshot_rate: float,
                               bird_rate: float, mode: str, node_id: str, 
                               output_dir: Path) -> dict:
        """Generate a single node's audio file."""
        
        duration_seconds = duration_hours * 3600
        min_gap = 5.0
        
        self.update_progress(10)
        
        # Calculate events for gunshots
        gunshot_events = []
        if mode in ["gunshots", "both"] and self.gunshot_clips:
            num_gunshot_types = len(set(c.category for c in self.gunshot_clips))
            expected_gunshots = gunshot_rate * num_gunshot_types * duration_hours
            actual_gunshots = np.random.poisson(expected_gunshots)
            
            self.log(f"  Planning ~{actual_gunshots} gunshots ({num_gunshot_types} firearm types)")
            
            for _ in range(actual_gunshots):
                clip = random.choice(self.gunshot_clips)
                max_time = duration_seconds - clip.duration_seconds - 1
                if max_time > 0:
                    timestamp = random.uniform(0, max_time)
                    gunshot_events.append((timestamp, clip))
        
        # Calculate events for bird calls
        bird_events = []
        if mode in ["birds", "both"] and self.bird_clips:
            num_bird_types = len(set(c.category for c in self.bird_clips))
            # Bird rate is TOTAL per hour (not per species)
            expected_birds = bird_rate * duration_hours
            actual_birds = np.random.poisson(expected_birds)
            
            self.log(f"  Planning ~{actual_birds} bird calls ({num_bird_types} species)")
            
            for _ in range(actual_birds):
                clip = random.choice(self.bird_clips)
                max_time = duration_seconds - clip.duration_seconds - 1
                if max_time > 0:
                    timestamp = random.uniform(0, max_time)
                    bird_events.append((timestamp, clip))
        
        # Combine and sort all events
        all_events = gunshot_events + bird_events
        all_events.sort(key=lambda x: x[0])
        
        self.update_progress(20)
        
        # Remove overlapping events
        filtered_events = []
        last_end = -min_gap
        
        for timestamp, clip in all_events:
            if timestamp >= last_end + min_gap:
                filtered_events.append((timestamp, clip))
                last_end = timestamp + clip.duration_seconds
        
        self.log(f"  After removing overlaps: {len(filtered_events)} total events")
        self.update_progress(30)
        
        # Create audio buffer
        self.log("  Creating audio buffer...")
        total_samples = int(duration_seconds * SAMPLE_RATE)
        audio_buffer = np.zeros(total_samples, dtype=np.float32)
        self.update_progress(40)
        
        # Insert clips
        self.log("  Inserting audio clips...")
        self.events = []
        
        for i, (timestamp, clip) in enumerate(filtered_events):
            start_sample = int(timestamp * SAMPLE_RATE)
            end_sample = start_sample + len(clip.audio_data)
            
            # Ensure we don't exceed buffer
            if end_sample <= len(audio_buffer):
                audio_buffer[start_sample:end_sample] += clip.audio_data
            
            self.events.append({
                'timestamp': timestamp,
                'type': clip.clip_type,
                'category': clip.category,
                'clip_name': clip.name,
                'clip_duration': clip.duration_seconds
            })
            
            if len(filtered_events) > 0:
                progress = 40 + (i / len(filtered_events)) * 40
                self.update_progress(progress)
        
        self.update_progress(80)
        
        # Normalize
        max_val = np.max(np.abs(audio_buffer))
        if max_val > 1.0:
            audio_buffer = audio_buffer / max_val * 0.95
            self.log(f"  Normalized audio (peak was {max_val:.2f})")
        
        # Convert to int16
        audio_int16 = (audio_buffer * 32767).astype(np.int16)
        
        # Save files
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Audio file
        duration_str = f"{int(duration_hours)}hr" if duration_hours == int(duration_hours) else f"{duration_hours:.1f}hr"
        audio_filename = f"node_{node_id}_{duration_str}_{timestamp_str}.wav"
        audio_path = output_dir / audio_filename
        
        self.log(f"  Saving: {audio_filename}")
        wavfile.write(audio_path, SAMPLE_RATE, audio_int16)
        self.update_progress(90)
        
        # Ground truth log
        log_filename = f"node_{node_id}_{duration_str}_{timestamp_str}_log.json"
        log_path = output_dir / log_filename
        self._save_log(log_path, node_id, duration_hours, mode)
        
        self.update_progress(100)
        
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        
        # Count by type
        gunshot_count = sum(1 for e in self.events if e['type'] == 'GUNSHOT')
        bird_count = sum(1 for e in self.events if e['type'] == 'BIRD')
        
        return {
            'audio_file': str(audio_path),
            'log_file': str(log_path),
            'gunshot_events': gunshot_count,
            'bird_events': bird_count,
            'total_events': len(self.events),
            'size_mb': file_size_mb
        }
    
    def _save_log(self, path: Path, node_id: str, duration_hours: float, mode: str):
        """Save ground truth log as JSON."""
        gunshot_count = sum(1 for e in self.events if e['type'] == 'GUNSHOT')
        bird_count = sum(1 for e in self.events if e['type'] == 'BIRD')

        events_list = []
        for event in self.events:
            ts = event['timestamp']
            hours = int(ts // 3600)
            minutes = int((ts % 3600) // 60)
            seconds = ts % 60

            events_list.append({
                "timestamp_seconds": round(ts, 3),
                "timestamp_formatted": f"{hours:02d}:{minutes:02d}:{seconds:05.2f}",
                "type": event['type'],
                "category": event['category'],
                "clip_name": event['clip_name'],
                "duration_seconds": round(event.get('clip_duration', 0), 3)
            })

        log_data = {
            "metadata": {
                "node_id": node_id,
                "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "duration_hours": duration_hours,
                "duration_seconds": duration_hours * 3600,
                "sample_rate": SAMPLE_RATE,
                "mode": mode
            },
            "summary": {
                "total_events": len(self.events),
                "gunshot_events": gunshot_count,
                "bird_events": bird_count
            },
            "events": events_list
        }

        with open(path, 'w') as f:
            json.dump(log_data, f, indent=2)


# ============================================================================
# GUI
# ============================================================================

class SimpleGeneratorGUI:
    """Simple GUI with mode selection."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Digital Twin Audio Generator v2.1")
        self.root.geometry("520x620")
        self.root.resizable(False, False)
        
        # Center window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (520 // 2)
        y = (self.root.winfo_screenheight() // 2) - (620 // 2)
        self.root.geometry(f"520x620+{x}+{y}")
        
        # Variables
        self.mode = tk.StringVar(value="both")
        self.duration = tk.DoubleVar(value=12.0)
        self.gunshot_rate = tk.DoubleVar(value=1.0)
        self.bird_rate = tk.DoubleVar(value=5.0)
        self.num_nodes = tk.IntVar(value=1)
        self.output_dir = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        
        self._build_gui()
        self._check_data_folders()
    
    def _check_data_folders(self):
        """Check what data is available and update UI."""
        gunshot_folders = find_gunshot_folders()
        bird_folders = find_bird_folders()
        
        status_parts = []
        if gunshot_folders:
            status_parts.append(f"{len(gunshot_folders)} firearm types")
        if bird_folders:
            status_parts.append(f"{len(bird_folders)} bird species")
        
        if status_parts:
            self.data_status.config(text="Found: " + ", ".join(status_parts), foreground='green')
        else:
            self.data_status.config(text="No data found in Data/ folder", foreground='red')
    
    def _build_gui(self):
        """Build the GUI."""
        
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill='both', expand=True)
        
        # Title
        title = ttk.Label(main, text="Digital Twin Audio Generator",
                         font=('Helvetica', 18, 'bold'))
        title.pack(pady=(0, 5))
        
        subtitle = ttk.Label(main, text="Generate test audio for Shaman detection system",
                            foreground='gray')
        subtitle.pack(pady=(0, 5))
        
        # Data status
        self.data_status = ttk.Label(main, text="Checking data...", foreground='gray')
        self.data_status.pack(pady=(0, 15))
        
        # Mode selection
        mode_frame = ttk.LabelFrame(main, text="Mode", padding=10)
        mode_frame.pack(fill='x', pady=(0, 10))
        
        modes = [
            ("gunshots", "Gunshots only"),
            ("birds", "Bird calls only"),
            ("both", "Both (mixed)")
        ]
        
        mode_row = ttk.Frame(mode_frame)
        mode_row.pack(fill='x')
        
        for value, text in modes:
            ttk.Radiobutton(mode_row, text=text, variable=self.mode, 
                           value=value, command=self._update_ui).pack(side='left', padx=10)
        
        # Settings
        settings = ttk.LabelFrame(main, text="Settings", padding=10)
        settings.pack(fill='x', pady=(0, 10))
        
        # Duration
        row1 = ttk.Frame(settings)
        row1.pack(fill='x', pady=5)
        ttk.Label(row1, text="Duration:", width=15).pack(side='left')
        self.duration_scale = ttk.Scale(row1, from_=1, to=24, variable=self.duration,
                                        orient='horizontal', length=200)
        self.duration_scale.pack(side='left')
        self.duration_label = ttk.Label(row1, text="12 hours", width=10)
        self.duration_label.pack(side='left', padx=10)
        self.duration.trace_add('write', self._update_duration_label)
        
        # Gunshot rate
        row2 = ttk.Frame(settings)
        row2.pack(fill='x', pady=5)
        ttk.Label(row2, text="Gunshot rate:", width=15).pack(side='left')
        self.gunshot_scale = ttk.Scale(row2, from_=0.5, to=10, variable=self.gunshot_rate,
                                       orient='horizontal', length=200)
        self.gunshot_scale.pack(side='left')
        self.gunshot_label = ttk.Label(row2, text="1.0/hr/type", width=10)
        self.gunshot_label.pack(side='left', padx=10)
        self.gunshot_rate.trace_add('write', self._update_gunshot_label)
        
        # Bird rate
        row3 = ttk.Frame(settings)
        row3.pack(fill='x', pady=5)
        ttk.Label(row3, text="Bird call rate:", width=15).pack(side='left')
        self.bird_scale = ttk.Scale(row3, from_=1, to=30, variable=self.bird_rate,
                                    orient='horizontal', length=200)
        self.bird_scale.pack(side='left')
        self.bird_label = ttk.Label(row3, text="5/hr total", width=10)
        self.bird_label.pack(side='left', padx=10)
        self.bird_rate.trace_add('write', self._update_bird_label)
        
        # Number of nodes
        row4 = ttk.Frame(settings)
        row4.pack(fill='x', pady=5)
        ttk.Label(row4, text="Number of nodes:", width=15).pack(side='left')
        ttk.Spinbox(row4, from_=1, to=20, textvariable=self.num_nodes, width=10).pack(side='left')
        
        # Output directory
        row5 = ttk.Frame(settings)
        row5.pack(fill='x', pady=5)
        ttk.Label(row5, text="Save to:", width=15).pack(side='left')
        ttk.Entry(row5, textvariable=self.output_dir, width=30).pack(side='left', padx=(0, 5))
        ttk.Button(row5, text="...", width=3, command=self._browse_output).pack(side='left')
        
        # Estimate
        self.estimate_label = ttk.Label(main, text="", foreground='gray')
        self.estimate_label.pack(pady=10)
        self._update_estimate()
        
        # Bind updates
        self.duration.trace_add('write', lambda *args: self._update_estimate())
        self.gunshot_rate.trace_add('write', lambda *args: self._update_estimate())
        self.bird_rate.trace_add('write', lambda *args: self._update_estimate())
        self.mode.trace_add('write', lambda *args: self._update_estimate())
        
        # Progress
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(main, variable=self.progress_var, 
                                            maximum=100, length=450)
        self.progress_bar.pack(pady=10)
        
        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(main, textvariable=self.status_var)
        self.status_label.pack()
        
        # Generate button
        self.generate_btn = ttk.Button(main, text="Generate Audio",
                                       command=self._start_generation)
        self.generate_btn.pack(pady=20, ipadx=20, ipady=10)
        
        # Footer
        footer_text = "Output: WAV (44.1kHz, mono, 16-bit)"
        if not PYDUB_AVAILABLE:
            footer_text += " | MP3 support: Install pydub"
        footer = ttk.Label(main, text=footer_text, foreground='gray', font=('Helvetica', 10))
        footer.pack(side='bottom')
        
        # Initial UI update
        self._update_ui()
    
    def _update_ui(self):
        """Update UI based on mode selection."""
        mode = self.mode.get()
        
        # Enable/disable rate sliders based on mode
        if mode == "gunshots":
            self.gunshot_scale.state(['!disabled'])
            self.bird_scale.state(['disabled'])
        elif mode == "birds":
            self.gunshot_scale.state(['disabled'])
            self.bird_scale.state(['!disabled'])
        else:  # both
            self.gunshot_scale.state(['!disabled'])
            self.bird_scale.state(['!disabled'])
        
        self._update_estimate()
    
    def _update_duration_label(self, *args):
        val = self.duration.get()
        if val == int(val):
            self.duration_label.config(text=f"{int(val)} hours")
        else:
            self.duration_label.config(text=f"{val:.1f} hours")
    
    def _update_gunshot_label(self, *args):
        self.gunshot_label.config(text=f"{self.gunshot_rate.get():.1f}/hr/type")
    
    def _update_bird_label(self, *args):
        self.bird_label.config(text=f"{int(self.bird_rate.get())}/hr total")
    
    def _update_estimate(self):
        try:
            duration = self.duration.get()
            mode = self.mode.get()
            
            gunshot_folders = find_gunshot_folders()
            bird_folders = find_bird_folders()
            
            gunshots = 0
            birds = 0
            
            if mode in ["gunshots", "both"] and gunshot_folders:
                # Gunshot rate is per type
                gunshots = int(self.gunshot_rate.get() * len(gunshot_folders) * duration)
            if mode in ["birds", "both"] and bird_folders:
                # Bird rate is total
                birds = int(self.bird_rate.get() * duration)
            
            total = gunshots + birds
            size_gb = (44100 * 2 * duration * 3600) / (1024 * 1024 * 1024)
            
            parts = []
            if gunshots > 0:
                parts.append(f"~{gunshots} gunshots")
            if birds > 0:
                parts.append(f"~{birds} bird calls")
            
            if parts:
                self.estimate_label.config(text=f"{' + '.join(parts)}, ~{size_gb:.1f} GB")
            else:
                self.estimate_label.config(text="No data available for selected mode")
        except:
            pass
    
    def _browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_dir.set(path)
    
    def _start_generation(self):
        """Start generation."""
        mode = self.mode.get()
        
        gunshot_folders = find_gunshot_folders()
        bird_folders = find_bird_folders()
        
        # Validate data exists
        if mode in ["gunshots", "both"] and not gunshot_folders:
            messagebox.showerror("Error", 
                "No gunshot folders found!\n\n"
                "Looking for folders ending with '_Zoom' in:\n"
                f"  {DATA_DIR}\n"
                f"  {DATA_DIR / 'Gunshots'}")
            return
        
        if mode in ["birds", "both"] and not bird_folders:
            messagebox.showerror("Error",
                f"No bird call folders found!\n\n"
                f"Looking in: {BIRDCALLS_DIR}\n\n"
                "Run download_birds_helper.py to get bird recordings.")
            return
        
        self.generate_btn.config(state='disabled')
        self.progress_var.set(0)
        
        thread = threading.Thread(target=self._run_generation)
        thread.start()
    
    def _run_generation(self):
        """Run generation in background."""
        
        def progress_callback(message, progress):
            if message:
                self.root.after(0, lambda: self.status_var.set(message[:50]))
            if progress is not None:
                self.root.after(0, lambda: self.progress_var.set(progress))
        
        try:
            mode = self.mode.get()
            
            generator = AudioGenerator(progress_callback)
            
            # Load clips
            progress_callback("Loading audio clips...", 0)
            gunshot_count, bird_count = generator.load_clips(mode)
            
            if mode in ["gunshots", "both"] and gunshot_count == 0:
                raise Exception("No gunshot clips loaded!")
            if mode in ["birds", "both"] and bird_count == 0:
                raise Exception("No bird call clips loaded!\n\nMake sure pydub and ffmpeg are installed for MP3 support.")
            
            # Generate
            results = generator.generate(
                duration_hours=self.duration.get(),
                gunshot_rate=self.gunshot_rate.get(),
                bird_rate=self.bird_rate.get(),
                mode=mode,
                num_nodes=self.num_nodes.get(),
                output_dir=Path(self.output_dir.get())
            )
            
            # Success message
            total_gunshots = sum(r['gunshot_events'] for r in results)
            total_birds = sum(r['bird_events'] for r in results)
            total_size = sum(r['size_mb'] for r in results)
            
            msg = f"Successfully generated {len(results)} file(s)!\n\n"
            if total_gunshots > 0:
                msg += f"Gunshots: {total_gunshots}\n"
            if total_birds > 0:
                msg += f"Bird calls: {total_birds}\n"
            msg += f"Total size: {total_size:.1f} MB\n\n"
            msg += f"Saved to:\n{self.output_dir.get()}"
            
            self.root.after(0, lambda: messagebox.showinfo("Generation Complete", msg))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        
        finally:
            self.root.after(0, lambda: self.generate_btn.config(state='normal'))
            self.root.after(0, lambda: self.status_var.set("Ready"))
            self.root.after(0, lambda: self.progress_var.set(0))
    
    def run(self):
        self.root.mainloop()


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Print startup info
    print("Digital Twin Audio Generator v2.1")
    print("="*50)
    print(f"Data directory: {DATA_DIR}")
    
    gunshot_folders = find_gunshot_folders()
    bird_folders = find_bird_folders()
    
    print(f"\nGunshot folders found: {len(gunshot_folders)}")
    for f in gunshot_folders:
        print(f"  - {f.name}")
    
    print(f"\nBird call folders found: {len(bird_folders)}")
    for f in bird_folders:
        audio_count = len(list(f.glob("*.mp3")) + list(f.glob("*.wav")) + 
                        list(f.glob("*.MP3")) + list(f.glob("*.WAV")))
        print(f"  - {f.name} ({audio_count} files)")
    
    print(f"\nMP3 support: {'Yes (pydub installed)' if PYDUB_AVAILABLE else 'No - install pydub and ffmpeg'}")
    print()
    
    app = SimpleGeneratorGUI()
    app.run()


if __name__ == "__main__":
    main()
