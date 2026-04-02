#!/usr/bin/env python3
"""
First-time setup and launch script.
Double-click this file to get started!
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    print("=" * 50)
    print(" Gunshot Audio Generator - Setup")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher required!")
        print(f"   You have: Python {sys.version}")
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Install requirements
    print("\n📦 Installing requirements...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "numpy", "scipy", "--quiet"
        ])
        print("✅ Requirements installed")
    except Exception as e:
        print(f"❌ Failed to install requirements: {e}")
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    # Check for clips folder
    script_dir = Path(__file__).parent
    clips_dir = script_dir / "clips"
    
    if not clips_dir.exists():
        print(f"\n⚠️  No 'clips' folder found!")
        print(f"   Expected location: {clips_dir}")
        print("\n   Please create a 'clips' folder with gunshot WAV files:")
        print("   clips/")
        print("   ├── Colt1911_Zoom/")
        print("   │   └── *.wav")
        print("   ├── Glock9_Zoom/")
        print("   │   └── *.wav")
        print("   └── ...")
        input("\nPress Enter to exit...")
        sys.exit(1)
    else:
        # Count clips
        wav_count = len(list(clips_dir.rglob("*.wav")))
        print(f"✅ Found {wav_count} audio clips in 'clips' folder")
    
    # Launch the app
    print("\n Launching generator...")
    print("=" * 50)
    
    generator_script = script_dir / "simple_generator.py"
    
    if not generator_script.exists():
        print(f"❌ Could not find simple_generator.py")
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    os.chdir(script_dir)
    subprocess.call([sys.executable, str(generator_script)])


if __name__ == "__main__":
    main()
