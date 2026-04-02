#  Gunshot Audio Generator

Generate test audio files for the Shaman detection system.

## Setup (One Time)

1. Install Python requirements:
   ```
   pip install numpy scipy
   ```

2. Make sure the `clips` folder contains gunshot audio files:
   ```
   clips/
   ├── Colt1911_Zoom/
   │   └── *.wav files
   ├── Glock9_Zoom/
   │   └── *.wav files
   └── ... other firearms
   ```

## Usage

Double-click `simple_generator.py` or run:
```
python simple_generator.py
```

### Settings

| Setting | Description |
|---------|-------------|
| **Duration** | Length of audio file (1-24 hours) |
| **Gunshot rate** | How many shots per hour per firearm type |
| **Number of nodes** | Generate multiple files at once |
| **Save to** | Where to save the output files |

### Output

For each node, you get:
- `node_001_12hr_YYYYMMDD_HHMMSS.wav` - The audio file
- `node_001_12hr_YYYYMMDD_HHMMSS_log.txt` - Ground truth timestamps

## Example Log Output

```
Ground Truth Log - Node 001
Generated: 2026-03-30 10:15:23
Duration: 12 hours
Total Events: 84
==================================================

TIMESTAMP        | FIREARM          | CLIP
--------------------------------------------------
00:05:23.45  | Glock 19         | ZM_001A_S03
00:12:07.89  | M16              | ZM_005B_S01
00:45:32.10  | WASR             | ZM_012A_S02
...
```

## Questions?

Contact the Digital Twin team.
