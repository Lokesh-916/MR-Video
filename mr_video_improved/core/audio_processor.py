import os
import subprocess
from pathlib import Path
from typing import Optional

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

from core import logger


class AudioProcessor:
    """
    Extracts audio from video and transcribes it using faster-whisper (Local, Free).
    """

    def __init__(self, model_size: str = "base", device: str = "cpu"):
        self.model_size = model_size
        self.device = device
        self.model = None

    def _load_model(self):
        if WhisperModel is None:
            logger.error("faster-whisper is not installed. Please run: pip install faster-whisper")
            return False
        
        if self.model is None:
            logger.info(f"Loading Whisper model ({self.model_size}) on {self.device}...")
            self.model = WhisperModel(self.model_size, device=self.device, compute_type="int8")
        return True

    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        """Extracts audio to a wav file using ffmpeg."""
        logger.info(f"Extracting audio from {video_path}...")
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",          # No video
            "-acodec", "pcm_s16le", # 16-bit PCM
            "-ar", "16000", # 16kHz
            "-ac", "1",     # Mono
            audio_path
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg audio extraction failed: {e.stderr.decode()}")
            return False

    def transcribe(self, audio_path: str) -> list[dict]:
        """
        Transcribes audio and returns a list of segments with timestamps.
        """
        if not self._load_model():
            return []

        logger.info(f"Transcribing audio: {audio_path}...")
        segments, info = self.model.transcribe(audio_path, beam_size=5)
        
        results = []
        for segment in segments:
            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })
            
        logger.ok(f"Transcription complete: {len(results)} segments.")
        return results

    def process_video(self, video_path: str, output_dir: str) -> list[dict]:
        """Full pipeline: Extract -> Transcribe."""
        audio_name = Path(video_path).stem + ".wav"
        audio_path = os.path.join(output_dir, audio_name)
        os.makedirs(output_dir, exist_ok=True)

        if not self.extract_audio(video_path, audio_path):
            return []

        transcription = self.transcribe(audio_path)
        return transcription
