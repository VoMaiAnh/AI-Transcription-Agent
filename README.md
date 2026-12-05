<div align="center">
  <img src="https://github.com/user-attachments/assets/c04827c7-e05f-445b-861c-cc97a81400b1" alt="SYNCRA Logo" width="640" height="360" />

  # SYNCRA - AI Media Studio
</div>

An AI-powered audio/video transcription and text-to-speech application using Whisper, Parakeet TDT, and Supertonic 3. This tool converts audio and video files into accurate text transcriptions and can synthesize on-device preset voices from text.
<img width="955" height="468" alt="Captura de pantalla 2026-06-07 104000" src="https://github.com/user-attachments/assets/5f498794-d1b3-4841-b3c6-d356871e54c5" />


## Features

### Speech-to-Text (STT)
- **High-accuracy speech-to-text transcription** using OpenAI Whisper
- **NVIDIA Parakeet TDT 0.6B v3** on ONNX Runtime for word-timed subtitles in 25 European languages (the int8 model, about 670 MB, downloads on first use)
- **Multiple model options** from fast (tiny) to high-accuracy (large)
- **Video file support** with automatic audio extraction
- **Subtitle generation** in SRT and VTT formats

### Text-to-Speech (TTS)
- **Supertonic 3** for ONNX Runtime on-device multilingual speech synthesis
- **Built-in voice styles** M1-M5 and F1-F5 across 31 supported language codes
- **Speed and pitch control** for customized output
- **Text to Speech screen** for speaking any text, with playback of past results in the Archive

### Web Interface
- **Modern React frontend** with Vite for fast development
- **Responsive design** that works on all devices
- **Real-time progress** indicators
- **History management** for transcriptions and TTS results

### 🖥️ App Screenshots

<details>
  <summary>View Project Dashboard</summary>
  <img width="955" height="468" alt="Captura de pantalla 2026-06-07 104000" src="https://github.com/user-attachments/assets/db53367a-fc9b-4ce8-9d63-b68f169691b4" />
</details>

<details>
  <summary>View Live Editor Tab</summary>
  <img width="951" height="467" alt="Captura de pantalla 2026-06-07 104319" src="https://github.com/user-attachments/assets/1f697836-433b-4f11-b5ed-8de4535e51ea" />
</details>

<details>
  <summary>View Dubbing Studio Tab</summary>
  <img width="947" height="463" alt="Captura de pantalla 2026-06-07 103856" src="https://github.com/user-attachments/assets/dc884a54-42ca-4fb0-ac8d-7c6840d56357" />
  <img width="949" height="464" alt="Captura de pantalla 2026-06-07 103943" src="https://github.com/user-attachments/assets/b54e45de-d21d-47c9-8eec-c926d6863b8d" />
</details>

<details>
  <summary>View Archive & History Tab</summary>
  <img width="952" height="471" alt="Captura de pantalla 2026-06-07 104336" src="https://github.com/user-attachments/assets/409cc46e-672e-4d6a-82dc-9f0555e98a29" />
</details>

<details>
  <summary>View AI Tools Status Tab</summary>
  <img width="953" height="467" alt="Captura de pantalla 2026-06-07 104347" src="https://github.com/user-attachments/assets/c07ee7a3-e227-492a-b721-6877b86a5617" />
</details>

## Project Structure

```
AI-Transcription-Agent/
├── app/                    # Backend (FastAPI)
│   ├── __init__.py
│   ├── main.py            # FastAPI application entry
│   ├── config.py          # Configuration and settings
│   ├── models/            # Pydantic models
│   │   ├── transcription.py
│   │   └── tts.py
│   ├── routers/           # API routers
│   │   ├── __init__.py
│   │   ├── transcription.py
│   │   └── tts.py
│   ├── services/          # Business logic
│   │   ├── __init__.py
│   │   ├── transcription_service.py
│   │   ├── tts_service.py
│   │   └── subtitle_service.py
│   ├── utils/             # Utilities
│   │   ├── __init__.py
│   │   └── file_utils.py
│   └── storage/           # File storage
│       ├── __init__.py
│       └── local.py
├── frontend/              # Frontend (React + Vite)
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── components/
│       ├── api/
│       └── types/
├── uploads/               # Uploaded files storage
├── requirements.txt       # Python dependencies
├── requirements-dev.txt   # Tests and git hooks
└── README.md
```

## Prerequisites

Before running this project, ensure you have:

- **Python 3.10+**
- **FFmpeg** (Required for audio processing)
- **Git** (For cloning the repository)
- **Node.js 18+** (For frontend development)
- **Docker Desktop** (Runs PostgreSQL and Garage; see [Storage](#storage-postgresql-and-garage))

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/VoMaiAnh/AI-Transcription-Agent.git
cd AI-Transcription-Agent
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

**Activate the virtual environment:**

- Windows:
  ```bash
  .venv\Scripts\activate
  ```
- Linux/macOS:
  ```bash
  source .venv/bin/activate
  ```

### 3. Upgrade pip and setuptools

```bash
pip install --upgrade pip setuptools wheel
```

> This prevents `ModuleNotFoundError: No module named 'pkg_resources'` errors during installation.

### 4. Optional: Install OpenAI Whisper Directly

`requirements.txt` installs `openai-whisper`. If your platform needs the GitHub build, install it directly:

```bash
pip install git+https://github.com/openai/whisper.git
```

### 5. Install Other Dependencies

```bash
pip install -r requirements.txt
```

To run the tests or the git hooks, install the development tools instead. They include everything above:

```bash
pip install -r requirements-dev.txt
```

### 6. Install FFmpeg

**Windows (using winget):**
```bash
winget install --id=Gyan.FFmpeg -e
```

**macOS (using Homebrew):**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install ffmpeg
```

### 7. Verify FFmpeg Installation

```bash
ffmpeg -version
```

If the command doesn't work, restart your terminal and try again.

### 8. Install Frontend Dependencies

```bash
cd frontend
npm install
```

## Configuration

### Storage: PostgreSQL and Garage

SYNCRA keeps archive records in **PostgreSQL** and media files (sources, subtitles, renders, audio) in **Garage**, a self-hosted S3-compatible object store. Both run in Docker.

1. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Run the one-time setup from the project root:
   ```bash
   python scripts/setup_storage.py --capacity 100G
   ```
   It creates `.env` and `deploy/garage/garage.toml` with random secrets, starts both containers, creates the `syncra` bucket and an access key, and saves the key in `.env`. It is safe to run again.
3. If you have an archive from an older version in `uploads/`, copy it over:
   ```bash
   python scripts/migrate_legacy_archive.py --dry-run   # preview
   python scripts/migrate_legacy_archive.py
   ```
   The migration never changes `uploads/`. Delete that folder yourself once the app works with the migrated data.
4. After a reboot, start the containers with `docker compose up -d`.

`http://localhost:8000/health` reports whether the database and storage are reachable.

**Without Docker**, set these in `.env` to use SQLite and a local folder instead:

```env
DATABASE_URL=sqlite:///./uploads/syncra.db
STORAGE_BACKEND=local
LOCAL_STORAGE_DIR=./uploads/storage
```

### Environment Variables

`scripts/setup_storage.py` writes a complete `.env`. The main settings are:

```env
# STT Model Configuration
STT_MODEL=base
DEVICE=cpu
WHISPER_MODEL=base
PARAKEET_MODEL=nvidia/parakeet-tdt-0.6b-v3
# int8 (about 670 MB, faster on CPU) or empty for full precision (about 2.5 GB)
PARAKEET_QUANTIZATION=int8

# TTS Model Configuration
TTS_MODEL=Supertone/supertonic-3

# Application settings
MAX_FILE_SIZE=52428800

# Server settings
HOST=127.0.0.1
PORT=8000
DEBUG=true

# Archive records
DATABASE_URL=postgresql+psycopg://syncra:<password>@localhost:5432/syncra

# Media files (Garage)
STORAGE_BACKEND=s3
S3_ENDPOINT_URL=http://localhost:3900
S3_REGION=garage
S3_BUCKET=syncra
S3_ACCESS_KEY_ID=<written by setup script>
S3_SECRET_ACCESS_KEY=<written by setup script>

# Optional: scratch folder for running jobs (defaults to the system temp dir)
# WORK_DIR=
```

### FFmpeg Path Configuration (Windows Only)

If you encounter the warning `Couldn't find ffmpeg or avconv`, you need to configure the FFmpeg path:

**Find your FFmpeg installation path:**
```bash
where ffmpeg
```

**Add to your Python script (if needed):**
```python
from pydub import AudioSegment

# Replace with your actual FFmpeg path
AudioSegment.converter = r"C:\Users\PC\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-x.x.x-full_build\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\Users\PC\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-x.x.x-full_build\bin\ffprobe.exe"
```

## Usage

### Running the Backend

```bash
# From the project root
python -m app.main
```

Or using uvicorn directly:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

> **Network access.** The API has no login, so by default it only accepts connections from this computer. Anyone who can reach it can read and delete your archive. To use SYNCRA from another device, set `HOST=0.0.0.0` in `.env`, and only on a network you trust. `python -m app.main` prints a warning when it is open to the network.

The API will be available at:
- **API:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

### Running the Frontend

```bash
# From the frontend directory
cd frontend
npm run dev
```

The frontend will be available at http://localhost:3000

### Building the Frontend for Production

```bash
cd frontend
npm run build
```

The built files will be in `frontend/dist/`.

### Using the API Directly

#### Transcribe Audio/Video

```bash
curl -X POST http://localhost:8000/api/v1/transcribe \
  -F "file=@audio.mp3" \
  -F "language=en" \
  -F "model=whisper-base"
```

#### Synthesize Speech

```bash
curl -X POST http://localhost:8000/api/v1/tts/synthesize \
  -F "text=Hello, this is a test." \
  -F "model=Supertone/supertonic-3" \
  -F "voice=M1" \
  -F "language=en" \
  -F "speed=1.0" \
  -F "pitch=1.0" \
  -o output.wav
```

#### Download Subtitle

```bash
curl "http://localhost:8000/api/v1/subtitle/{transcription_id}?format=srt" \
  -o subtitle.srt
```

#### Create Subtitled Video

```bash
curl -X POST http://localhost:8000/api/v1/subtitle/{transcription_id}/embed \
  -F "mode=soft" \
  -F "format=srt" \
  -o subtitled-video.mkv
```

Use `mode=hard` to burn subtitles into an MP4.

#### Create Dubbed Video

```bash
curl -X POST http://localhost:8000/api/v1/dub/{transcription_id} \
  -F "language=es" \
  -F "voice=M1" \
  -F "original_volume=0.15" \
  -o dubbed-video.mp4
```

`language` is the track to dub: `original`, or a translation saved earlier with `POST /api/v1/transcription/{id}/translate`. Voices are `M1`-`M5` and `F1`-`F5`.

## API Endpoints

### Transcription

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/models` | List available STT models |
| POST | `/api/v1/transcribe` | Transcribe audio/video file |
| GET | `/api/v1/transcription/{id}` | Get transcription by ID |
| DELETE | `/api/v1/transcription/{id}` | Delete transcription |
| GET | `/api/v1/list` | List all transcriptions |
| GET | `/api/v1/subtitle/{id}?format=srt` | Download subtitle (SRT/VTT) |
| POST | `/api/v1/subtitle/{id}` | Backward-compatible subtitle download |
| POST | `/api/v1/subtitle/{id}/embed` | Create soft or hard subtitled video |
| POST | `/api/v1/dub/{id}` | Create first-pass dubbed video |

### Text-to-Speech

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/tts/models` | List TTS models |
| GET | `/api/v1/tts/voices` | List available voices |
| POST | `/api/v1/tts/synthesize` | Synthesize speech from text |
| GET | `/api/v1/tts/result/{id}` | Get TTS result by ID |
| GET | `/api/v1/tts/result/{id}/audio` | Stream a saved TTS result's audio |
| DELETE | `/api/v1/tts/result/{id}` | Delete TTS result |
| GET | `/api/v1/tts/list` | List all TTS results |

### Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |

## Supported Formats

### Audio Formats
- MP3, WAV, FLAC, OGG, M4A, AAC

### Video Formats
- MP4, MOV, MKV, WEBM, AVI

### Subtitle Formats
- SRT (SubRip)
- VTT (WebVTT)

### Maximum File Size
- Default: 50 MB

## System Requirements

- **OS:** Windows 10/11, macOS 10.15+, or Linux
- **RAM:** Minimum 8GB (16GB recommended for larger models)
- **Storage:** At least 5GB free space for models and dependencies
- **GPU:** CUDA-compatible GPU recommended for faster processing (optional)

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'pkg_resources'`

**Solution:**
```bash
pip install --upgrade setuptools wheel
pip install git+https://github.com/openai/whisper.git
```

### Issue: `pydub - Couldn't find ffmpeg or avconv`

**Solution:**
1. Verify FFmpeg is installed: `ffmpeg -version`
2. Find FFmpeg path: `where ffmpeg` (Windows) or `which ffmpeg` (Linux/macOS)
3. Configure the path in your code (see Configuration section)
4. Or add FFmpeg to your system PATH environment variable

### Issue: Installing from requirements.txt fails

**Solution:**
If installing `openai-whisper` from requirements.txt fails with a build error, install it directly from GitHub:
```bash
pip install git+https://github.com/openai/whisper.git
pip install -r requirements.txt
```

### Issue: Can't find FFmpeg installation path

**Solution:**
Open Command Prompt and run:
```bash
where ffmpeg
```

If nothing appears, navigate to:
```
%LOCALAPPDATA%\Microsoft\WinGet\Packages
```
Look for the folder starting with `Gyan.FFmpeg` and navigate to the `bin` subfolder inside.

## Key Dependencies

- **openai-whisper** - OpenAI's Whisper model for speech recognition
- **onnx-asr** - Runs NVIDIA Parakeet TDT 0.6B v3 with ONNX Runtime, no NeMo or GPU needed
- **supertonic** - ONNX Runtime on-device multilingual text-to-speech
- **pydub** - Audio manipulation and processing
- **pydantic-settings** - Configuration management
- **FFmpeg** - Backend for audio/video processing
- **React + Vite** - Modern frontend framework

See `requirements.txt` for the complete list of Python dependencies.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Specify your license here - e.g., MIT, Apache 2.0]

## Author

**VoMaiAnh**
- GitHub: [@VoMaiAnh](https://github.com/VoMaiAnh)

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for the powerful transcription model
- [Supertonic 3](https://github.com/supertone-inc/supertonic) for on-device multilingual TTS
- [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) and [onnx-asr](https://github.com/istupakov/onnx-asr) for ONNX speech recognition
- [pydub](https://github.com/jiaaro/pydub) for audio processing capabilities
- [FFmpeg](https://ffmpeg.org/) for multimedia framework

## Support

If you encounter any issues or have questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Open an [issue](https://github.com/VoMaiAnh/AI-Transcription-Agent/issues) on GitHub
