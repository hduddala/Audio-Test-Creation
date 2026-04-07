# Digital Twin Audio Generator v2.1

Generate test audio files with gunshots, bird calls, or both for the Shaman detection system.

---

## Quick Start

### Step 1: Install Dependencies

```bash
pip install numpy scipy pydub
```

Also install ffmpeg (needed for MP3-to-WAV conversion):
- **Mac**: `brew install ffmpeg`
- **Windows**: Download from https://ffmpeg.org and add to PATH
- **Linux**: `sudo apt install ffmpeg`

### Step 2: Download the Data

The audio data (gunshots + bird calls) is hosted on Google Drive due to file size (~744 MB).

**[Download Dataset from Google Drive](https://drive.google.com/drive/folders/1vatbzghEARpUS0F2gXlV57nVFvvOHCQ4?usp=sharing)**

After downloading, place the `Gunshots/` and `BirdCalls/` folders inside `Data/` so your project looks like this:

```
Audio Test Creation/
├── simple_generator.py    <-- Main app
├── run.py                 <-- Setup & launcher
├── README.md
└── Data/
    ├── Gunshots/
    │   ├── Colt1911_Zoom/
    │   ├── Glock9_Zoom/
    │   ├── M16_Zoom/
    │   ├── Rem700_Zoom/
    │   ├── Ruger357_Zoom/
    │   ├── SW22_Zoom/
    │   └── WASR_Zoom/
    └── BirdCalls/
        ├── Black_Antshrike/
        ├── Fiery_Aracari/
        ├── Great_Tinamou/
        ├── Montezuma_Oropendola/
        └── Scarlet_Macaw/
```

### Step 3: Run the Generator

```bash
python simple_generator.py
```

---

## Features

### Three Modes

| Mode | Description |
|------|-------------|
| **Gunshots only** | Insert only gunshot sounds |
| **Bird calls only** | Insert only bird call sounds |
| **Both (mixed)** | Insert both types randomly |

### Settings

| Setting | Description |
|---------|-------------|
| Duration | Length of output audio (1-24 hours) |
| Gunshot rate | Gunshots per hour per firearm type |
| Bird call rate | Bird calls per hour (total, any species) |
| Number of nodes | Generate multiple files at once |
| Save to | Output directory |

---

## Output Files

For each node:

1. **Audio file**: `node_001_12hr_YYYYMMDD_HHMMSS.wav`
2. **Ground truth log**: `node_001_12hr_YYYYMMDD_HHMMSS_log.json`

### Ground Truth Log Format (JSON)

```json
{
  "metadata": {
    "node_id": "001",
    "generated_at": "2026-03-30 10:15:23",
    "duration_hours": 12.0,
    "duration_seconds": 43200.0,
    "sample_rate": 44100,
    "mode": "both"
  },
  "summary": {
    "total_events": 156,
    "gunshot_events": 84,
    "bird_events": 72
  },
  "events": [
    {
      "timestamp_seconds": 135.34,
      "timestamp_formatted": "00:02:15.34",
      "type": "BIRD",
      "category": "Scarlet Macaw",
      "clip_name": "XC1085669",
      "duration_seconds": 4.521
    },
    {
      "timestamp_seconds": 323.45,
      "timestamp_formatted": "00:05:23.45",
      "type": "GUNSHOT",
      "category": "Glock9",
      "clip_name": "ZM_001A_S03",
      "duration_seconds": 2.103
    }
  ]
}
```

---

## Bird Species (Osa Peninsula, Costa Rica)

| Species | Scientific Name |
|---------|-----------------|
| Scarlet Macaw | Ara macao |
| Great Tinamou | Tinamus major |
| Fiery-billed Aracari | Pteroglossus frantzii |
| Montezuma Oropendola | Psarocolius montezuma |
| Black-hooded Antshrike | Thamnophilus bridgesi |

---

## Troubleshooting

### "No gunshot clips found"
Make sure your gunshot folders are inside `Data/Gunshots/`:
```
Data/Gunshots/Colt1911_Zoom/
Data/Gunshots/Glock9_Zoom/
...
```

### "No bird call clips found"
Download the dataset from the Google Drive link above and place `BirdCalls/` inside `Data/`.

### "pydub not available"
Install pydub and ffmpeg:
```bash
pip install pydub
brew install ffmpeg  # Mac
```

---

## Credits

- Gunshot recordings: CADRE Forensics Dataset (NIJ Grant 2016-DN-BX-0183)
- Bird recordings: [xeno-canto.org](https://xeno-canto.org) (Creative Commons)
