"""
Schemas for stem separation API.

Defines request/response models for the Demucs audio source separation feature.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class StemType(str, Enum):
    """
    Types of audio stems that can be separated.

    Note: The htdemucs_ft model outputs stems in this order:
    drums, bass, other, vocals (alphabetically: bass, drums, other, vocals)
    """

    DRUMS = "drums"
    BASS = "bass"
    VOCALS = "vocals"
    OTHER = "other"


class JobStatus(str, Enum):
    """Status of a stem separation job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class OutputFormat(str, Enum):
    """Supported output audio formats."""

    MP3 = "mp3"
    WAV = "wav"


class StemFile(BaseModel):
    """Metadata for a separated stem file."""

    type: StemType
    format: OutputFormat
    size_bytes: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    waveform: Optional[List[float]] = Field(
        default=None,
        description="Waveform visualization data (amplitude values 0.0-1.0)",
    )


class StemSeparationResponse(BaseModel):
    """Response when starting a separation job."""

    job_id: str
    status: JobStatus
    message: str


class StemStatusResponse(BaseModel):
    """Response for job status queries."""

    job_id: str
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    current_step: str
    stems: Optional[List[StemFile]] = None
    error_message: Optional[str] = None


class JobInfo(BaseModel):
    """Internal job tracking information."""

    job_id: str
    user_id: str
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    current_step: str = "Queued"
    output_dir: Optional[str] = None
    output_format: OutputFormat = OutputFormat.MP3
    stems: Optional[List[StemFile]] = None
    error_message: Optional[str] = None
    original_filename: Optional[str] = None
    duration_seconds: Optional[float] = None
