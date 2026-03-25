"""
Stem separation service using Demucs.

Provides audio source separation into 4 stems (drums, bass, vocals, other)
using the htdemucs_ft model.
"""

import asyncio
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model

from app.config import get_settings
from app.schemas.stem_separation import JobStatus, OutputFormat, StemFile, StemType
from app.services.job_manager import JobManager, get_job_manager
from app.utils.logger import get_logger
from app.utils.waveform_generator import WaveformGenerator

logger = get_logger(__name__)

# Video formats that require audio extraction
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"}

# Audio formats supported directly
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}


class StemSeparationService:
    """Service for separating audio into stems using Demucs."""

    def __init__(self):
        self._model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model_name = "htdemucs_ft"
        self._settings = get_settings()
        # Expected stem order from htdemucs_ft model
        # This matches the output tensor order from apply_model()
        self._expected_stem_order = ["drums", "bass", "other", "vocals"]

        # Initialize waveform generator
        self._waveform_generator = WaveformGenerator(sample_size=100)

        # Ensure output directory exists
        self._base_output_dir = Path(
            getattr(self._settings, "stem_output_dir", "temp/stems")
        )
        self._base_output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"StemSeparationService initialized with device: {self._device}")

    def _ensure_model_loaded(self) -> None:
        """Lazy load the Demucs model."""
        if self._model is None:
            logger.info(f"Loading Demucs model '{self._model_name}'...")
            self._model = get_model(name=self._model_name)
            self._model.to(self._device)
            self._model.eval()

            # Verify stem order matches expectations
            model_sources = self._model.sources
            if model_sources != self._expected_stem_order:
                logger.warning(
                    f"Model stem order {model_sources} differs from expected "
                    f"{self._expected_stem_order}. Audio stems may be mislabeled!"
                )

            logger.info(
                f"Model loaded. Stems order: {self._model.sources}, "
                f"Sample rate: {self._model.samplerate} Hz"
            )

    def _is_video_file(self, filename: str) -> bool:
        """Check if the file is a video format."""
        ext = Path(filename).suffix.lower()
        return ext in VIDEO_EXTENSIONS

    def _is_audio_file(self, filename: str) -> bool:
        """Check if the file is a supported audio format."""
        ext = Path(filename).suffix.lower()
        return ext in AUDIO_EXTENSIONS

    async def extract_audio_from_video(
        self, video_path: str, output_path: str
    ) -> bool:
        """Extract audio from video using ffmpeg."""
        import shutil
        import subprocess

        cmd = [
            "ffmpeg",
            "-i",
            video_path,
            "-vn",  # No video
            "-acodec",
            "pcm_s16le",  # WAV format
            "-ar",
            "44100",  # Sample rate
            "-ac",
            "2",  # Stereo
            "-y",  # Overwrite output
            output_path,
        ]

        try:
            ffmpeg_path = shutil.which("ffmpeg")
            if not ffmpeg_path:
                logger.error("FFmpeg not found in PATH")
                return False

            logger.info(f"Using FFmpeg at: {ffmpeg_path}")
            logger.info(f"Extracting audio: {video_path} -> {output_path}")

            # Use synchronous subprocess to avoid Windows asyncio NotImplementedError
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False
                )
            )

            if result.returncode != 0:
                error_msg = result.stderr.decode() if result.stderr else "Unknown error"
                logger.error(f"FFmpeg error (exit code {result.returncode}): {error_msg}")
                return False

            logger.info("Audio extraction successful")
            return True
        except FileNotFoundError as e:
            logger.error(f"FFmpeg not found. Please install FFmpeg. Error: {e}")
            return False
        except Exception as e:
            import traceback
            logger.error(f"Error extracting audio: {type(e).__name__}: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False

    def _load_audio(
        self, path: str, target_sr: int, device: torch.device
    ) -> torch.Tensor:
        """
        Load an audio file, resample if needed, and move to device.

        Uses soundfile to avoid FFmpeg dependency issues on Windows.
        Returns a tensor of shape (1, channels, samples) ready for the model.
        """
        # soundfile returns (samples, channels) as float32 numpy array
        data, sr = sf.read(path, dtype="float32")

        # Convert to torch tensor in (channels, samples) layout
        if data.ndim == 1:
            waveform = torch.from_numpy(data).unsqueeze(0)  # mono -> (1, samples)
        else:
            waveform = torch.from_numpy(data.T)  # (channels, samples)

        # Resample if necessary
        if sr != target_sr:
            logger.info(f"Resampling {sr} Hz -> {target_sr} Hz")
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)

        # Ensure stereo (model expects 2-channel input)
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 2:
            waveform = waveform[:2]

        return waveform.unsqueeze(0).to(device)  # add batch dim

    def _save_stem_wav(
        self, stem_data: torch.Tensor, output_path: str, sample_rate: int
    ) -> int:
        """Save a stem as WAV file. Returns file size in bytes."""
        # (channels, samples) -> (samples, channels)
        stem_np = stem_data.cpu().numpy().T
        sf.write(output_path, stem_np, sample_rate)
        return os.path.getsize(output_path)

    def _convert_to_mp3(self, wav_path: str, mp3_path: str, bitrate: int = 320) -> int:
        """Convert WAV to MP3 using lameenc. Returns file size in bytes."""
        try:
            import lameenc

            # Read WAV file
            data, sr = sf.read(wav_path, dtype="int16")

            # Ensure stereo
            if data.ndim == 1:
                data = np.column_stack([data, data])

            # Create encoder
            encoder = lameenc.Encoder()
            encoder.set_bit_rate(bitrate)
            encoder.set_in_sample_rate(sr)
            encoder.set_channels(2)
            encoder.set_quality(2)  # High quality

            # Encode
            mp3_data = encoder.encode(data.tobytes())
            mp3_data += encoder.flush()

            # Write MP3 file
            with open(mp3_path, "wb") as f:
                f.write(mp3_data)

            return os.path.getsize(mp3_path)

        except ImportError:
            logger.warning("lameenc not available, keeping WAV format")
            # Fall back to copying WAV
            shutil.copy(wav_path, mp3_path)
            return os.path.getsize(mp3_path)

    async def separate_stems(
        self,
        audio_bytes: bytes,
        filename: str,
        job_id: str,
        output_format: OutputFormat,
        job_manager: JobManager,
    ) -> list[StemFile]:
        """
        Separate audio into stems.

        Args:
            audio_bytes: Raw audio/video file bytes
            filename: Original filename (used to detect format)
            job_id: Job ID for progress tracking
            output_format: Output format (MP3 or WAV)
            job_manager: Job manager for progress updates

        Returns:
            List of StemFile metadata for the separated stems
        """
        # Create job output directory
        job_output_dir = self._base_output_dir / job_id
        job_output_dir.mkdir(parents=True, exist_ok=True)

        await job_manager.set_output_dir(job_id, str(job_output_dir))

        temp_dir = None
        try:
            # Create temp directory for processing
            temp_dir = tempfile.mkdtemp()
            input_path = os.path.join(temp_dir, filename)

            # Save uploaded file
            await job_manager.update_progress(job_id, 5, "Saving uploaded file")
            with open(input_path, "wb") as f:
                f.write(audio_bytes)

            # Extract audio from video if needed
            if self._is_video_file(filename):
                await job_manager.update_progress(
                    job_id, 10, "Extracting audio from video"
                )
                audio_path = os.path.join(temp_dir, "extracted_audio.wav")
                success = await self.extract_audio_from_video(input_path, audio_path)
                if not success:
                    raise ValueError(
                        "Failed to extract audio from video. Is FFmpeg installed?"
                    )
                input_path = audio_path
            elif not self._is_audio_file(filename):
                raise ValueError(f"Unsupported file format: {filename}")

            # Load model
            await job_manager.update_progress(job_id, 15, "Loading model")
            self._ensure_model_loaded()

            # Load audio
            await job_manager.update_progress(job_id, 20, "Loading audio")
            waveform = self._load_audio(
                input_path, self._model.samplerate, self._device
            )
            duration_sec = waveform.shape[-1] / self._model.samplerate
            await job_manager.set_duration(job_id, duration_sec)
            logger.info(f"Loaded audio: {duration_sec:.1f}s")

            # Separate stems
            await job_manager.update_progress(job_id, 25, "Separating stems")

            # Run separation in thread pool to avoid blocking
            def run_separation():
                with torch.no_grad():
                    return apply_model(self._model, waveform, device=self._device)

            loop = asyncio.get_event_loop()
            sources = await loop.run_in_executor(None, run_separation)

            # Remove batch dimension: (batch, stems, channels, samples) -> (stems, channels, samples)
            sources = sources[0]

            # Save stems
            # IMPORTANT: The order of stem_names MUST match the order of sources tensor
            # The sources tensor from apply_model() is in the same order as model.sources
            stems: list[StemFile] = []
            stem_names = self._model.sources  # e.g., ['drums', 'bass', 'other', 'vocals']

            for i, stem_name in enumerate(stem_names):
                progress = 85 + (i * 3)
                await job_manager.update_progress(job_id, progress, f"Saving {stem_name}")

                stem_type = StemType(stem_name)
                wav_path = str(job_output_dir / f"{stem_name}.wav")

                # Save as WAV first
                self._save_stem_wav(sources[i], wav_path, self._model.samplerate)

                # Generate waveform data from the audio
                logger.info(f"Generating waveform for {stem_name}")
                waveform_data = self._waveform_generator.generate_waveform(wav_path)

                # Convert to MP3 if requested
                if output_format == OutputFormat.MP3:
                    mp3_path = str(job_output_dir / f"{stem_name}.mp3")
                    size_bytes = self._convert_to_mp3(wav_path, mp3_path)
                    # Remove WAV file after conversion
                    os.remove(wav_path)
                    final_format = OutputFormat.MP3
                else:
                    size_bytes = os.path.getsize(wav_path)
                    final_format = OutputFormat.WAV

                stems.append(
                    StemFile(
                        type=stem_type,
                        format=final_format,
                        size_bytes=size_bytes,
                        duration_seconds=duration_sec,
                        waveform=waveform_data,
                    )
                )

            await job_manager.update_progress(job_id, 100, "Complete")
            logger.info(f"Separation complete for job {job_id}")

            return stems

        except Exception as e:
            logger.error(f"Separation failed for job {job_id}: {e}")
            raise

        finally:
            # Cleanup temp directory
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

    def get_stem_path(
        self, job_id: str, stem_type: StemType, output_format: OutputFormat
    ) -> Optional[Path]:
        """Get the file path for a specific stem."""
        ext = output_format.value
        stem_path = self._base_output_dir / job_id / f"{stem_type.value}.{ext}"

        if stem_path.exists():
            return stem_path
        return None

    def get_job_output_dir(self, job_id: str) -> Optional[Path]:
        """Get the output directory for a job."""
        job_dir = self._base_output_dir / job_id
        if job_dir.exists():
            return job_dir
        return None

    async def cleanup_job_files(self, job_id: str) -> bool:
        """Delete all files for a job."""
        job_dir = self._base_output_dir / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            logger.info(f"Cleaned up files for job {job_id}")
            return True
        return False


# Singleton instance
_stem_separation_service: Optional[StemSeparationService] = None


@lru_cache
def get_stem_separation_service() -> StemSeparationService:
    """Get the singleton StemSeparationService instance."""
    global _stem_separation_service
    if _stem_separation_service is None:
        _stem_separation_service = StemSeparationService()
    return _stem_separation_service
