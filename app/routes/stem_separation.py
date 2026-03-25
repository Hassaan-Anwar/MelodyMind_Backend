"""
Stem separation routes for MelodyMind.

Provides endpoints for:
- Uploading audio/video files for stem separation
- Checking job status
- Downloading separated stems
"""

import asyncio
from pathlib import Path
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.models.user import User
from app.schemas.stem_separation import (
    JobStatus,
    OutputFormat,
    StemSeparationResponse,
    StemStatusResponse,
    StemType,
)
from app.services.job_manager import JobManager, get_job_manager
from app.services.stem_separation import (
    StemSeparationService,
    get_stem_separation_service,
)
from app.utils.dependencies import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/stems", tags=["stem-separation"])

# Maximum file sizes
MAX_AUDIO_SIZE = 50 * 1024 * 1024  # 50MB for audio
MAX_VIDEO_SIZE = 200 * 1024 * 1024  # 200MB for video

# Supported file extensions
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALL_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def _get_file_extension(filename: str) -> str:
    """Get lowercase file extension."""
    return Path(filename).suffix.lower()


def _is_video(filename: str) -> bool:
    """Check if file is a video."""
    return _get_file_extension(filename) in VIDEO_EXTENSIONS


async def _process_separation(
    job_id: str,
    audio_bytes: bytes,
    filename: str,
    output_format: OutputFormat,
    stem_service: StemSeparationService,
    job_manager: JobManager,
) -> None:
    """Background task to process stem separation."""
    try:
        stems = await stem_service.separate_stems(
            audio_bytes=audio_bytes,
            filename=filename,
            job_id=job_id,
            output_format=output_format,
            job_manager=job_manager,
        )
        await job_manager.complete_job(job_id, stems)
    except Exception as e:
        logger.error(f"Separation failed for job {job_id}: {e}")
        await job_manager.fail_job(job_id, str(e))


@router.post("/separate", response_model=StemSeparationResponse)
async def separate_stems(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(..., description="Audio or video file to separate"),
    output_format: str = Form(default="mp3", description="Output format: mp3 or wav"),
    current_user: User = Depends(get_current_user),
    stem_service: StemSeparationService = Depends(get_stem_separation_service),
    job_manager: JobManager = Depends(get_job_manager),
) -> StemSeparationResponse:
    """
    Start a stem separation job.

    Accepts audio files (WAV, MP3, M4A, FLAC, OGG) or video files (MP4, MOV, AVI, MKV, WebM).
    Video files will have their audio track extracted before separation.

    Returns a job_id immediately. Poll /status/{job_id} for progress.
    """
    # Validate filename and extension
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    ext = _get_file_extension(audio.filename)
    if ext not in ALL_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Supported: {', '.join(sorted(ALL_EXTENSIONS))}",
        )

    # Validate output format
    try:
        output_fmt = OutputFormat(output_format.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid output format. Use 'mp3' or 'wav'",
        )

    # Read and validate file size
    audio_bytes = await audio.read()
    file_size = len(audio_bytes)

    max_size = MAX_VIDEO_SIZE if _is_video(audio.filename) else MAX_AUDIO_SIZE
    if file_size > max_size:
        max_mb = max_size // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {max_mb}MB",
        )

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    # Create job
    job_id = await job_manager.create_job(
        user_id=str(current_user.id),
        output_format=output_fmt,
        original_filename=audio.filename,
    )

    # Start background processing
    background_tasks.add_task(
        _process_separation,
        job_id,
        audio_bytes,
        audio.filename,
        output_fmt,
        stem_service,
        job_manager,
    )

    return StemSeparationResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        message="Stem separation started. Poll /status/{job_id} for progress.",
    )


@router.get("/status/{job_id}", response_model=StemStatusResponse)
async def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> StemStatusResponse:
    """Get the current status of a stem separation job."""
    job = await job_manager.get_job_for_user(job_id, str(current_user.id))

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return StemStatusResponse(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        stems=job.stems,
        error_message=job.error_message,
    )


@router.get("/download/{job_id}/{stem_type}")
async def download_stem(
    job_id: str,
    stem_type: StemType,
    current_user: User = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
    stem_service: StemSeparationService = Depends(get_stem_separation_service),
) -> FileResponse:
    """Download a specific stem file."""
    job = await job_manager.get_job_for_user(job_id, str(current_user.id))

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Job not complete. Status: {job.status.value}",
        )

    stem_path = stem_service.get_stem_path(job_id, stem_type, job.output_format)

    if not stem_path or not stem_path.exists():
        raise HTTPException(status_code=404, detail="Stem file not found")

    media_type = "audio/mpeg" if job.output_format == OutputFormat.MP3 else "audio/wav"
    filename = f"{stem_type.value}.{job.output_format.value}"

    return FileResponse(
        path=str(stem_path),
        media_type=media_type,
        filename=filename,
    )


@router.delete("/job/{job_id}")
async def cleanup_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
    stem_service: StemSeparationService = Depends(get_stem_separation_service),
) -> dict:
    """
    Clean up job files and remove from tracking.

    This is optional - jobs are automatically cleaned up after timeout.
    """
    job = await job_manager.get_job_for_user(job_id, str(current_user.id))

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Delete files
    await stem_service.cleanup_job_files(job_id)

    # Remove from job manager
    await job_manager.delete_job(job_id)

    return {"message": "Job cleaned up successfully"}


@router.get("/jobs")
async def list_user_jobs(
    current_user: User = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> list[StemStatusResponse]:
    """List all stem separation jobs for the current user."""
    jobs = await job_manager.get_user_jobs(str(current_user.id))

    return [
        StemStatusResponse(
            job_id=job.job_id,
            status=job.status,
            progress=job.progress,
            current_step=job.current_step,
            stems=job.stems,
            error_message=job.error_message,
        )
        for job in jobs
    ]
