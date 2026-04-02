#!/usr/bin/env python3
"""
Digital Twin Audio Generator - Simple Version
Shaman Gunshot Detection System

A simple tool for generating test audio files with random gunshots.
Just set duration, frequency, and click Generate!

Requirements:
    pip install numpy scipy

Usage:
    python simple_generator.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import os
import random
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable
import numpy as np
from scipy.io import wavfile
from scipy import signal


# ============================================================================
# CONFIGURATION
# ============================================================================

# Audio settings (fixed for simplicity)
SAMPLE_RATE = 44100  # Hz
CHANNELS = 1         # Mono  
BIT_DEPTH = 16       # bits

# Find clips directory (relative to this script)
SCRIPT_DIR = Path(__file__).parent.resolve()
CLIPS_DIR = SCRIPT_DIR / "Data"  # Changed from "clips" to "Data"

# Default output location
DEFAULT_OUTPUT_DIR = Path.home() / "Desktop"


# ============================================================================
# AUDIO ENGINE (Simplified)
# ============================================================================

class SimpleAudioGenerator:
    """Simplified audio generation engine."""
    
    def __init__(self, progress_callback: Callable = None):
        self.progress_callback = progress_callback or (lambda msg, pct: None)
        self.clips = []
        self.events = []
    
    def log(self, message: str):
        self.progress_callback(message, None)
    
    def update_progress(self, value: float):
        self.progress_callback(None, value)
    
    def load_clips(self) -> int:
        """Load all gunshot clips from the clips directory."""
        self.clips = []
        
        if not CLIPS_DIR.exists():
            raise FileNotFoundError(
                f"Data folder not found: {CLIPS_DIR}\n\n"
                "Please make sure there's a 'Data' folder next to this script with gunshot WAV files.\n"
                "Structure:\n"
                "  Data/\n"
                "    Colt1911_Zoom/\n"
                "      *.wav\n"
                "    Glock9_Zoom/\n"
                "      *.wav\n"
                "    ..."
            )
        
        # Find all WAV files in subdirectories
        for firearm_dir in sorted(CLIPS_DIR.iterdir()):
            if not firearm_dir.is_dir():
                continue
            
            firearm_name = firearm_dir.name.replace("_Zoom", "").replace("_", " ")
            wav_files = list(firearm_dir.glob("*.wav")) + list(firearm_dir.glob("*.WAV"))
            
            if not wav_files:
                continue
            
            self.log(f"Loading {firearm_name}...")
            
            # Load up to 5 random clips per firearm
            selected = random.sample(wav_files, min(5, len(wav_files)))
            
            for wav_file in selected:
                try:
                    clip_data = self._load_clip(wav_file)
                    self.clips.append({
                        'name': wav_file.stem,
                        'firearm': firearm_name,
                        'data': clip_data,
                        'duration': len(clip_data) / SAMPLE_RATE
                    })
                except Exception as e:
                    self.log(f"  Warning: Could not load {wav_file.name}")
        
        self.log(f"Loaded {len(self.clips)} clips from {len(list(CLIPS_DIR.iterdir()))} firearms")
        return len(self.clips)
    
    def _load_clip(self, filepath: Path) -> np.ndarray:
        """Load and preprocess a single WAV clip."""
        sample_rate, data = wavfile.read(filepath)
        
        # Convert to float
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)
        
        # Stereo to mono
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
        
        # Resample if needed
        if sample_rate != SAMPLE_RATE:
            num_samples = int(len(data) * SAMPLE_RATE / sample_rate)
            data = signal.resample(data, num_samples)
        
        return data
    
    def generate(self, duration_hours: float, frequency_per_hour: float, 
                 num_nodes: int, output_dir: Path) -> list:
        """Generate audio files for all nodes."""
        
        results = []
        
        for node_num in range(1, num_nodes + 1):
            node_id = f"{node_num:03d}"
            self.log(f"\n--- Generating Node {node_id} of {num_nodes} ---")
            
            result = self._generate_single_node(
                duration_hours, frequency_per_hour, node_id, output_dir
            )
            results.append(result)
        
        return results
    
    def _generate_single_node(self, duration_hours: float, frequency_per_hour: float,
                               node_id: str, output_dir: Path) -> dict:
        """Generate a single node's audio file."""
        
        duration_seconds = duration_hours * 3600
        min_gap = 5.0  # seconds between shots
        
        self.update_progress(10)
        
        # Calculate number of events
        total_frequency = frequency_per_hour * len(set(c['firearm'] for c in self.clips))
        expected_events = total_frequency * duration_hours
        actual_events = np.random.poisson(expected_events)
        
        self.log(f"Planning ~{actual_events} gunshot events...")
        self.update_progress(20)
        
        # Generate random timestamps
        events = []
        for _ in range(actual_events):
            clip = random.choice(self.clips)
            max_time = duration_seconds - clip['duration'] - 1
            timestamp = random.uniform(0, max_time)
            events.append((timestamp, clip))
        
        # Sort and remove overlaps
        events.sort(key=lambda x: x[0])
        filtered_events = []
        last_end = -min_gap
        
        for timestamp, clip in events:
            if timestamp >= last_end + min_gap:
                filtered_events.append((timestamp, clip))
                last_end = timestamp + clip['duration']
        
        self.log(f"Scheduled {len(filtered_events)} events (after removing overlaps)")
        self.update_progress(30)
        
        # Create audio buffer
        self.log("Creating audio buffer...")
        total_samples = int(duration_seconds * SAMPLE_RATE)
        audio_buffer = np.zeros(total_samples, dtype=np.float32)
        self.update_progress(40)
        
        # Insert gunshots
        self.log("Inserting gunshots...")
        self.events = []
        
        for i, (timestamp, clip) in enumerate(filtered_events):
            start_sample = int(timestamp * SAMPLE_RATE)
            end_sample = start_sample + len(clip['data'])
            
            audio_buffer[start_sample:end_sample] += clip['data']
            
            self.events.append({
                'timestamp': timestamp,
                'firearm': clip['firearm'],
                'clip_name': clip['name']
            })
            
            # Update progress
            if len(filtered_events) > 0:
                progress = 40 + (i / len(filtered_events)) * 40
                self.update_progress(progress)
        
        self.update_progress(80)
        
        # Normalize
        max_val = np.max(np.abs(audio_buffer))
        if max_val > 1.0:
            audio_buffer = audio_buffer / max_val * 0.95
        
        # Convert to int16
        audio_int16 = (audio_buffer * 32767).astype(np.int16)
        
        # Save files
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Audio file
        audio_filename = f"node_{node_id}_{duration_hours}hr_{timestamp_str}.wav"
        audio_path = output_dir / audio_filename
        
        self.log(f"Saving: {audio_filename}")
        wavfile.write(audio_path, SAMPLE_RATE, audio_int16)
        self.update_progress(90)
        
        # Ground truth log
        log_filename = f"node_{node_id}_{duration_hours}hr_{timestamp_str}_log.txt"
        log_path = output_dir / log_filename
        
        self._save_log(log_path, node_id, duration_hours)
        self.update_progress(100)
        
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        
        return {
            'audio_file': str(audio_path),
            'log_file': str(log_path),
            'events': len(self.events),
            'size_mb': file_size_mb
        }
    
    def _save_log(self, path: Path, node_id: str, duration_hours: float):
        """Save ground truth log."""
        with open(path, 'w') as f:
            f.write(f"Ground Truth Log - Node {node_id}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Duration: {duration_hours} hours\n")
            f.write(f"Total Events: {len(self.events)}\n")
            f.write("=" * 50 + "\n\n")
            f.write("TIMESTAMP        | FIREARM          | CLIP\n")
            f.write("-" * 50 + "\n")
            
            for event in self.events:
                ts = event['timestamp']
                hours = int(ts // 3600)
                minutes = int((ts % 3600) // 60)
                seconds = ts % 60
                timestamp_str = f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"
                
                f.write(f"{timestamp_str}  | {event['firearm']:<16} | {event['clip_name']}\n")


# ============================================================================
# SIMPLE GUI
# ============================================================================

class SimpleGeneratorGUI:
    """Dead-simple GUI with minimal options."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Gunshot Audio Generator")
        self.root.geometry("500x520")  # Increased height
        self.root.resizable(False, False)
        
        # Center window
        self.root.eval('tk::PlaceWindow . center')
        
        # Variables
        self.duration = tk.DoubleVar(value=12.0)
        self.frequency = tk.DoubleVar(value=1.0)
        self.num_nodes = tk.IntVar(value=1)
        self.output_dir = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        
        self._build_gui()
    
    def _build_gui(self):
        """Build the simple interface."""
        
        # Main container with padding
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill='both', expand=True)
        
        # Title
        title = ttk.Label(main, text="Digital Twin Audio Generator", 
                         font=('Helvetica', 18, 'bold'))
        title.pack(pady=(0, 5))
        
        subtitle = ttk.Label(main, text="Generate test audio for Shaman detection system",
                            foreground='gray')
        subtitle.pack(pady=(0, 20))
        
        # Settings frame
        settings = ttk.LabelFrame(main, text="Settings", padding=15)
        settings.pack(fill='x', pady=(0, 10))
        
        # Duration
        row1 = ttk.Frame(settings)
        row1.pack(fill='x', pady=8)
        
        ttk.Label(row1, text="Duration:", width=15).pack(side='left')
        
        duration_frame = ttk.Frame(row1)
        duration_frame.pack(side='left', fill='x', expand=True)
        
        self.duration_scale = ttk.Scale(
            duration_frame, from_=1, to=24, variable=self.duration,
            orient='horizontal', length=200
        )
        self.duration_scale.pack(side='left')
        
        self.duration_label = ttk.Label(duration_frame, text="12 hours", width=10)
        self.duration_label.pack(side='left', padx=10)
        
        self.duration.trace_add('write', self._update_duration_label)
        
        # Frequency
        row2 = ttk.Frame(settings)
        row2.pack(fill='x', pady=8)
        
        ttk.Label(row2, text="Gunshot rate:", width=15).pack(side='left')
        
        freq_frame = ttk.Frame(row2)
        freq_frame.pack(side='left', fill='x', expand=True)
        
        self.freq_scale = ttk.Scale(
            freq_frame, from_=0.5, to=10, variable=self.frequency,
            orient='horizontal', length=200
        )
        self.freq_scale.pack(side='left')
        
        self.freq_label = ttk.Label(freq_frame, text="1/hour", width=10)
        self.freq_label.pack(side='left', padx=10)
        
        self.frequency.trace_add('write', self._update_freq_label)
        
        # Number of nodes
        row3 = ttk.Frame(settings)
        row3.pack(fill='x', pady=8)
        
        ttk.Label(row3, text="Number of nodes:", width=15).pack(side='left')
        ttk.Spinbox(row3, from_=1, to=20, textvariable=self.num_nodes, 
                    width=10).pack(side='left')
        
        # Output location
        row4 = ttk.Frame(settings)
        row4.pack(fill='x', pady=8)
        
        ttk.Label(row4, text="Save to:", width=15).pack(side='left')
        ttk.Entry(row4, textvariable=self.output_dir, width=30).pack(side='left', padx=(0, 5))
        ttk.Button(row4, text="...", width=3, 
                   command=self._browse_output).pack(side='left')
        
        # Estimate
        self.estimate_label = ttk.Label(main, text="", foreground='gray')
        self.estimate_label.pack(pady=10)
        self._update_estimate()
        
        # Bind updates
        self.duration.trace_add('write', lambda *args: self._update_estimate())
        self.frequency.trace_add('write', lambda *args: self._update_estimate())
        self.num_nodes.trace_add('write', lambda *args: self._update_estimate())
        
        # Progress
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(
            main, variable=self.progress_var, maximum=100, length=400
        )
        self.progress_bar.pack(pady=10)
        
        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(main, textvariable=self.status_var)
        self.status_label.pack()
        
        # Generate button
        self.generate_btn = ttk.Button(
            main, text="Generate Audio", 
            command=self._start_generation,
            style='Accent.TButton'
        )
        self.generate_btn.pack(pady=20, ipadx=20, ipady=10)
        
        # Footer
        footer = ttk.Label(main, text="Files will be saved as WAV (44.1kHz, mono)", 
                          foreground='gray', font=('Helvetica', 10))
        footer.pack(side='bottom')
    
    def _update_duration_label(self, *args):
        val = self.duration.get()
        if val == int(val):
            self.duration_label.config(text=f"{int(val)} hours")
        else:
            self.duration_label.config(text=f"{val:.1f} hours")
    
    def _update_freq_label(self, *args):
        val = self.frequency.get()
        self.freq_label.config(text=f"{val:.1f}/hour")
    
    def _update_estimate(self):
        try:
            duration = self.duration.get()
            freq = self.frequency.get()
            nodes = self.num_nodes.get()
            
            # Estimate events (assuming ~7 firearm types)
            events_per_node = int(freq * 7 * duration)
            total_events = events_per_node * nodes
            
            # Estimate file size (44100 Hz * 2 bytes * duration in seconds)
            size_per_node = (44100 * 2 * duration * 3600) / (1024 * 1024 * 1024)  # GB
            total_size = size_per_node * nodes
            
            self.estimate_label.config(
                text=f"≈ {total_events} events total • ≈ {total_size:.1f} GB"
            )
        except:
            pass
    
    def _browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_dir.set(path)
    
    def _start_generation(self):
        """Start generation in background thread."""
        
        # Validate clips directory
        if not CLIPS_DIR.exists():
            messagebox.showerror(
                "Clips Not Found",
                f"Could not find gunshot clips at:\n{CLIPS_DIR}\n\n"
                "Please make sure there's a 'clips' folder next to this script "
                "containing the gunshot audio files."
            )
            return
        
        # Disable button
        self.generate_btn.config(state='disabled')
        self.progress_var.set(0)
        
        # Run in thread
        thread = threading.Thread(target=self._run_generation)
        thread.start()
    
    def _run_generation(self):
        """Run the generation (in background thread)."""
        
        def progress_callback(message, progress):
            if message:
                self.root.after(0, lambda: self.status_var.set(message))
            if progress is not None:
                self.root.after(0, lambda: self.progress_var.set(progress))
        
        try:
            generator = SimpleAudioGenerator(progress_callback)
            
            # Load clips
            progress_callback("Loading gunshot clips...", 0)
            clip_count = generator.load_clips()
            
            if clip_count == 0:
                raise Exception("No clips found in clips directory!")
            
            # Generate
            results = generator.generate(
                duration_hours=self.duration.get(),
                frequency_per_hour=self.frequency.get(),
                num_nodes=self.num_nodes.get(),
                output_dir=Path(self.output_dir.get())
            )
            
            # Success message
            total_events = sum(r['events'] for r in results)
            total_size = sum(r['size_mb'] for r in results)
            
            self.root.after(0, lambda: messagebox.showinfo(
                "Generation Complete",
                f"Successfully generated {len(results)} file(s)!\n\n"
                f"Total events: {total_events}\n"
                f"Total size: {total_size:.1f} MB\n\n"
                f"Saved to:\n{self.output_dir.get()}"
            ))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        
        finally:
            self.root.after(0, lambda: self.generate_btn.config(state='normal'))
            self.root.after(0, lambda: self.status_var.set("Ready"))
            self.root.after(0, lambda: self.progress_var.set(0))
    
    def run(self):
        """Start the application."""
        self.root.mainloop()


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Check for clips directory
    if not CLIPS_DIR.exists():
        print(f"Note: Clips directory not found at {CLIPS_DIR}")
        print("The GUI will prompt you to add clips when you try to generate.")
    
    app = SimpleGeneratorGUI()
    app.run()


if __name__ == "__main__":
    main()