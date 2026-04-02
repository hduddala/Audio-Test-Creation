#!/usr/bin/env python3
"""
Digital Twin Audio Generator for Shaman Gunshot Detection System

This tool generates 12-hour audio files with randomly inserted gunshot clips
for testing the Shaman gunshot detection system.

Usage:
    python generate_audio.py --config config.json --output output_dir/
    python generate_audio.py --clips-dir gunshots/ --output output_dir/

Author: Digital Twin Project Team
"""

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import wavfile
from scipy import signal


# ============================================================================
# CONFIGURATION
# ============================================================================

# Output audio specifications
OUTPUT_SAMPLE_RATE = 44100  # Hz
OUTPUT_CHANNELS = 1         # Mono
OUTPUT_BIT_DEPTH = 16       # bits (np.int16)

# Duration settings
HOURS_PER_FILE = 12
SECONDS_PER_HOUR = 3600
TOTAL_DURATION_SECONDS = HOURS_PER_FILE * SECONDS_PER_HOUR  # 43,200 seconds

# Safety margin to prevent clips from overlapping at hour boundaries
MIN_GAP_BETWEEN_SHOTS_SECONDS = 5.0


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class GunClip:
    """Represents a single gunshot audio clip."""
    filepath: Path
    name: str
    firearm_type: str
    audio_data: Optional[np.ndarray] = None
    original_sample_rate: Optional[int] = None
    duration_seconds: Optional[float] = None
    
    def load(self) -> None:
        """Load and preprocess the audio clip."""
        sample_rate, data = wavfile.read(self.filepath)
        self.original_sample_rate = sample_rate
        
        # Convert to float for processing
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.float32 or data.dtype == np.float64:
            pass  # Already float
        else:
            data = data.astype(np.float32)
        
        # Convert stereo to mono if needed
        if len(data.shape) > 1 and data.shape[1] > 1:
            data = np.mean(data, axis=1)
        
        # Resample if needed
        if sample_rate != OUTPUT_SAMPLE_RATE:
            num_samples = int(len(data) * OUTPUT_SAMPLE_RATE / sample_rate)
            data = signal.resample(data, num_samples)
        
        self.audio_data = data
        self.duration_seconds = len(data) / OUTPUT_SAMPLE_RATE


@dataclass
class GunClipConfig:
    """Configuration for a gunshot clip including its frequency."""
    clip: GunClip
    frequency_per_hour: float  # Expected occurrences per hour
    

@dataclass
class InsertionEvent:
    """Records a single gunshot insertion event."""
    timestamp_seconds: float
    clip_name: str
    firearm_type: str
    position_info: str = ""
    
    @property
    def timestamp_formatted(self) -> str:
        """Format timestamp as HH:MM:SS.mmm"""
        hours = int(self.timestamp_seconds // 3600)
        minutes = int((self.timestamp_seconds % 3600) // 60)
        seconds = self.timestamp_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
    
    def to_log_line(self) -> str:
        """Generate log line for ground truth file."""
        return f"{self.timestamp_formatted} | {self.firearm_type} | {self.clip_name}"


# ============================================================================
# AUDIO GENERATION
# ============================================================================

class DigitalTwinAudioGenerator:
    """Main class for generating 12-hour audio files with gunshot insertions."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the generator.
        
        Args:
            seed: Random seed for reproducibility. If None, uses current time.
        """
        self.seed = seed if seed is not None else int(datetime.now().timestamp())
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        self.clip_configs: list[GunClipConfig] = []
        self.events: list[InsertionEvent] = []
        
    def add_clip(self, filepath: Path, firearm_type: str, 
                 frequency_per_hour: float, name: Optional[str] = None) -> None:
        """
        Add a gunshot clip to the generator.
        
        Args:
            filepath: Path to the WAV file
            firearm_type: Type of firearm (e.g., "Glock19", "AK47")
            frequency_per_hour: Expected number of occurrences per hour
            name: Optional name for the clip (defaults to filename)
        """
        if name is None:
            name = filepath.stem
            
        clip = GunClip(
            filepath=filepath,
            name=name,
            firearm_type=firearm_type
        )
        clip.load()
        
        config = GunClipConfig(clip=clip, frequency_per_hour=frequency_per_hour)
        self.clip_configs.append(config)
        
        print(f"  Loaded: {clip.name} ({firearm_type})")
        print(f"    Duration: {clip.duration_seconds:.3f}s")
        print(f"    Frequency: {frequency_per_hour}/hour")
        
    def load_clips_from_directory(self, directory: Path, 
                                   default_frequency: float = 1.0) -> None:
        """
        Load all WAV clips from a directory structure.
        
        Expected structure:
            directory/
                FirearmType1/
                    clip1.wav
                    clip2.wav
                FirearmType2/
                    clip1.wav
                    ...
        
        Args:
            directory: Root directory containing firearm subdirectories
            default_frequency: Default frequency per hour for each clip
        """
        directory = Path(directory)
        
        for firearm_dir in sorted(directory.iterdir()):
            if firearm_dir.is_dir():
                firearm_type = firearm_dir.name.replace("_Zoom", "").replace("_", " ")
                
                wav_files = list(firearm_dir.glob("*.wav")) + list(firearm_dir.glob("*.WAV"))
                
                if wav_files:
                    print(f"\nLoading {firearm_type} ({len(wav_files)} clips)...")
                    
                    for wav_file in sorted(wav_files)[:10]:  # Limit to 10 per type
                        self.add_clip(
                            filepath=wav_file,
                            firearm_type=firearm_type,
                            frequency_per_hour=default_frequency
                        )

    def load_from_config(self, config_path: Path) -> None:
        """
        Load clips from a JSON configuration file.
        
        Config format:
        {
            "clips": [
                {
                    "filepath": "path/to/clip.wav",
                    "firearm_type": "Glock19",
                    "frequency_per_hour": 2.0,
                    "name": "optional_name"
                },
                ...
            ]
        }
        """
        with open(config_path) as f:
            config = json.load(f)
            
        for clip_config in config.get("clips", []):
            self.add_clip(
                filepath=Path(clip_config["filepath"]),
                firearm_type=clip_config["firearm_type"],
                frequency_per_hour=clip_config.get("frequency_per_hour", 1.0),
                name=clip_config.get("name")
            )
    
    def _generate_insertion_times(self) -> list[tuple[float, GunClipConfig]]:
        """
        Generate random insertion times for all clips based on their frequencies.
        
        Uses Poisson process: for each clip, generate events based on its
        frequency_per_hour rate across the 12-hour duration.
        
        Returns:
            List of (timestamp, clip_config) tuples sorted by timestamp
        """
        insertions = []
        
        for config in self.clip_configs:
            # Expected number of events over 12 hours
            expected_count = config.frequency_per_hour * HOURS_PER_FILE
            
            # Generate actual count using Poisson distribution
            actual_count = np.random.poisson(expected_count)
            
            # Generate random timestamps (uniformly distributed)
            # Leave margin at end for clip duration
            max_time = TOTAL_DURATION_SECONDS - config.clip.duration_seconds - 1.0
            
            for _ in range(actual_count):
                timestamp = random.uniform(0, max_time)
                insertions.append((timestamp, config))
        
        # Sort by timestamp
        insertions.sort(key=lambda x: x[0])
        
        # Remove overlapping insertions
        filtered = []
        last_end_time = -MIN_GAP_BETWEEN_SHOTS_SECONDS
        
        for timestamp, config in insertions:
            if timestamp >= last_end_time + MIN_GAP_BETWEEN_SHOTS_SECONDS:
                filtered.append((timestamp, config))
                last_end_time = timestamp + config.clip.duration_seconds
        
        return filtered
    
    def generate(self, output_path: Path, node_id: str = "001") -> Path:
        """
        Generate a 12-hour audio file with randomly inserted gunshots.
        
        Args:
            output_path: Directory to save output files
            node_id: Identifier for this node (used in filename)
            
        Returns:
            Path to the generated audio file
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Generating 12-hour audio for Node {node_id}")
        print(f"{'='*60}")
        print(f"Random seed: {self.seed}")
        print(f"Output sample rate: {OUTPUT_SAMPLE_RATE} Hz")
        print(f"Total duration: {HOURS_PER_FILE} hours ({TOTAL_DURATION_SECONDS} seconds)")
        
        # Generate insertion schedule
        print("\nGenerating insertion schedule...")
        insertions = self._generate_insertion_times()
        print(f"Scheduled {len(insertions)} gunshot events")
        
        # Create silent audio buffer (using int16 directly to save memory)
        print("\nCreating audio buffer...")
        total_samples = TOTAL_DURATION_SECONDS * OUTPUT_SAMPLE_RATE
        audio_buffer = np.zeros(total_samples, dtype=np.float32)
        
        # Insert gunshots
        print("Inserting gunshots...")
        self.events = []
        
        for i, (timestamp, config) in enumerate(insertions):
            clip = config.clip
            start_sample = int(timestamp * OUTPUT_SAMPLE_RATE)
            end_sample = start_sample + len(clip.audio_data)
            
            # Add clip to buffer (mixing, not replacing)
            audio_buffer[start_sample:end_sample] += clip.audio_data
            
            # Record event
            event = InsertionEvent(
                timestamp_seconds=timestamp,
                clip_name=clip.name,
                firearm_type=clip.firearm_type
            )
            self.events.append(event)
            
            if (i + 1) % 10 == 0 or i == len(insertions) - 1:
                print(f"  Inserted {i + 1}/{len(insertions)} events")
        
        # Normalize to prevent clipping
        max_val = np.max(np.abs(audio_buffer))
        if max_val > 1.0:
            print(f"Normalizing audio (peak was {max_val:.2f})")
            audio_buffer = audio_buffer / max_val * 0.95
        
        # Convert to int16
        audio_int16 = (audio_buffer * 32767).astype(np.int16)
        
        # Save audio file
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_filename = f"node_{node_id}_12hr_{timestamp_str}.wav"
        audio_path = output_path / audio_filename
        
        print(f"\nSaving audio to: {audio_path}")
        wavfile.write(audio_path, OUTPUT_SAMPLE_RATE, audio_int16)
        
        # Calculate file size
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        print(f"File size: {file_size_mb:.1f} MB")
        
        # Save ground truth log
        log_filename = f"node_{node_id}_12hr_{timestamp_str}_groundtruth.txt"
        log_path = output_path / log_filename
        self._save_ground_truth_log(log_path, node_id)
        
        # Save detailed JSON log
        json_filename = f"node_{node_id}_12hr_{timestamp_str}_groundtruth.json"
        json_path = output_path / json_filename
        self._save_json_log(json_path, node_id, audio_filename)
        
        print(f"\n{'='*60}")
        print("Generation complete!")
        print(f"{'='*60}")
        print(f"Audio file: {audio_path}")
        print(f"Ground truth log: {log_path}")
        print(f"JSON log: {json_path}")
        print(f"Total events: {len(self.events)}")
        
        return audio_path
    
    def _save_ground_truth_log(self, log_path: Path, node_id: str) -> None:
        """Save human-readable ground truth log."""
        with open(log_path, 'w') as f:
            f.write(f"# Ground Truth Log - Node {node_id}\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"# Random Seed: {self.seed}\n")
            f.write(f"# Total Events: {len(self.events)}\n")
            f.write(f"# Duration: {HOURS_PER_FILE} hours\n")
            f.write("#\n")
            f.write("# Format: TIMESTAMP | FIREARM_TYPE | CLIP_NAME\n")
            f.write("#" + "="*58 + "\n\n")
            
            for event in self.events:
                f.write(event.to_log_line() + "\n")
            
            f.write(f"\n# End of log - {len(self.events)} events total\n")
        
        print(f"Saved ground truth log: {log_path}")
    
    def _save_json_log(self, json_path: Path, node_id: str, audio_filename: str) -> None:
        """Save machine-readable JSON log."""
        log_data = {
            "metadata": {
                "node_id": node_id,
                "generated_at": datetime.now().isoformat(),
                "random_seed": self.seed,
                "duration_hours": HOURS_PER_FILE,
                "duration_seconds": TOTAL_DURATION_SECONDS,
                "sample_rate": OUTPUT_SAMPLE_RATE,
                "audio_file": audio_filename,
                "total_events": len(self.events)
            },
            "clip_configs": [
                {
                    "firearm_type": config.clip.firearm_type,
                    "clip_name": config.clip.name,
                    "frequency_per_hour": config.frequency_per_hour,
                    "duration_seconds": config.clip.duration_seconds
                }
                for config in self.clip_configs
            ],
            "events": [
                {
                    "timestamp_seconds": event.timestamp_seconds,
                    "timestamp_formatted": event.timestamp_formatted,
                    "firearm_type": event.firearm_type,
                    "clip_name": event.clip_name
                }
                for event in self.events
            ]
        }
        
        with open(json_path, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        print(f"Saved JSON log: {json_path}")


# ============================================================================
# STATISTICS AND SUMMARY
# ============================================================================

def print_summary(events: list[InsertionEvent]) -> None:
    """Print summary statistics of generated events."""
    if not events:
        print("No events generated.")
        return
    
    # Count by firearm type
    type_counts = {}
    for event in events:
        type_counts[event.firearm_type] = type_counts.get(event.firearm_type, 0) + 1
    
    print("\n" + "="*60)
    print("EVENT SUMMARY")
    print("="*60)
    print(f"Total events: {len(events)}")
    print(f"\nEvents by firearm type:")
    for firearm_type, count in sorted(type_counts.items()):
        rate = count / HOURS_PER_FILE
        print(f"  {firearm_type}: {count} ({rate:.2f}/hour)")
    
    # Time distribution
    hours = [int(e.timestamp_seconds // 3600) for e in events]
    print(f"\nEvents by hour:")
    for h in range(HOURS_PER_FILE):
        count = hours.count(h)
        bar = "█" * count
        print(f"  Hour {h:2d}: {count:3d} {bar}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate 12-hour audio files with random gunshot insertions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load clips from directory structure (each subdirectory = firearm type)
  python generate_audio.py --clips-dir ./gunshots/ --output ./output/

  # Use a configuration file for precise control
  python generate_audio.py --config config.json --output ./output/

  # Generate multiple nodes
  python generate_audio.py --clips-dir ./gunshots/ --output ./output/ --nodes 3

  # Set random seed for reproducibility
  python generate_audio.py --clips-dir ./gunshots/ --output ./output/ --seed 42
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--clips-dir", type=Path,
        help="Directory containing firearm subdirectories with WAV clips"
    )
    input_group.add_argument(
        "--config", type=Path,
        help="JSON configuration file specifying clips and frequencies"
    )
    
    # Output options
    parser.add_argument(
        "--output", "-o", type=Path, required=True,
        help="Output directory for generated files"
    )
    
    # Generation options
    parser.add_argument(
        "--nodes", "-n", type=int, default=1,
        help="Number of node audio files to generate (default: 1)"
    )
    parser.add_argument(
        "--seed", "-s", type=int, default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--frequency", "-f", type=float, default=1.0,
        help="Default frequency per hour when using --clips-dir (default: 1.0)"
    )
    parser.add_argument(
        "--max-clips-per-type", type=int, default=10,
        help="Maximum clips to load per firearm type (default: 10)"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("DIGITAL TWIN AUDIO GENERATOR")
    print("Shaman Gunshot Detection System")
    print("="*60)
    
    # Generate for each node
    for node_num in range(1, args.nodes + 1):
        node_id = f"{node_num:03d}"
        
        # Create generator with seed (increment seed for each node)
        seed = args.seed + node_num - 1 if args.seed else None
        generator = DigitalTwinAudioGenerator(seed=seed)
        
        # Load clips
        print(f"\nLoading audio clips...")
        if args.clips_dir:
            generator.load_clips_from_directory(
                args.clips_dir, 
                default_frequency=args.frequency
            )
        else:
            generator.load_from_config(args.config)
        
        if not generator.clip_configs:
            print("ERROR: No clips loaded!")
            sys.exit(1)
        
        print(f"\nLoaded {len(generator.clip_configs)} clip configurations")
        
        # Generate audio
        generator.generate(args.output, node_id=node_id)
        
        # Print summary
        print_summary(generator.events)
    
    print("\n" + "="*60)
    print("ALL NODES GENERATED SUCCESSFULLY")
    print("="*60)


if __name__ == "__main__":
    main()
