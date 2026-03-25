"""
Job manager for tracking long-running stem separation tasks.

Provides in-memory job tracking with async support for managing
the lifecycle of stem separation jobs.
"""

import asyncio
import uuid
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Dict, Optional

from app.schemas.stem_separation import JobInfo, JobStatus, OutputFormat, StemFile
from app.utils.logger import get_logger

logger = get_logger(__name__)


class JobManager:
    """Manages stem separation job lifecycle and state."""

    def __init__(self, job_timeout_hours: int = 1):
        self._jobs: Dict[str, JobInfo] = {}
        self._lock = asyncio.Lock()
        self._job_timeout = timedelta(hours=job_timeout_hours)
        self._created_at: Dict[str, datetime] = {}

    async def create_job(
        self,
        user_id: str,
        output_format: OutputFormat = OutputFormat.MP3,
        original_filename: Optional[str] = None,
    ) -> str:
        """Create a new job and return its ID."""
        job_id = str(uuid.uuid4())

        async with self._lock:
            self._jobs[job_id] = JobInfo(
                job_id=job_id,
                user_id=user_id,
                status=JobStatus.PENDING,
                progress=0,
                current_step="Queued",
                output_format=output_format,
                original_filename=original_filename,
            )
            self._created_at[job_id] = datetime.utcnow()

        logger.info(f"Created job {job_id} for user {user_id}")
        return job_id

    async def update_progress(
        self,
        job_id: str,
        progress: int,
        step: str,
    ) -> None:
        """Update job progress and current step."""
        async with self._lock:
            if job_id not in self._jobs:
                logger.warning(f"Attempted to update non-existent job {job_id}")
                return

            job = self._jobs[job_id]
            job.progress = min(max(progress, 0), 100)
            job.current_step = step
            job.status = JobStatus.PROCESSING

        logger.debug(f"Job {job_id}: {progress}% - {step}")

    async def set_output_dir(self, job_id: str, output_dir: str) -> None:
        """Set the output directory for a job."""
        async with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].output_dir = output_dir

    async def set_duration(self, job_id: str, duration_seconds: float) -> None:
        """Set the audio duration for a job."""
        async with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].duration_seconds = duration_seconds

    async def complete_job(
        self,
        job_id: str,
        stems: list[StemFile],
    ) -> None:
        """Mark job as completed with stem metadata."""
        async with self._lock:
            if job_id not in self._jobs:
                logger.warning(f"Attempted to complete non-existent job {job_id}")
                return

            job = self._jobs[job_id]
            job.status = JobStatus.COMPLETED
            job.progress = 100
            job.current_step = "Complete"
            job.stems = stems

        logger.info(f"Job {job_id} completed with {len(stems)} stems")

    async def fail_job(self, job_id: str, error: str) -> None:
        """Mark job as failed with error message."""
        async with self._lock:
            if job_id not in self._jobs:
                logger.warning(f"Attempted to fail non-existent job {job_id}")
                return

            job = self._jobs[job_id]
            job.status = JobStatus.FAILED
            job.current_step = "Failed"
            job.error_message = error

        logger.error(f"Job {job_id} failed: {error}")

    async def get_job(self, job_id: str) -> Optional[JobInfo]:
        """Get job information by ID."""
        async with self._lock:
            return self._jobs.get(job_id)

    async def get_job_for_user(self, job_id: str, user_id: str) -> Optional[JobInfo]:
        """Get job information if it belongs to the specified user."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if job and job.user_id == user_id:
                return job
            return None

    async def delete_job(self, job_id: str) -> bool:
        """Delete a job from tracking."""
        async with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                self._created_at.pop(job_id, None)
                logger.info(f"Deleted job {job_id}")
                return True
            return False

    async def cleanup_expired_jobs(self) -> int:
        """Remove jobs that have exceeded the timeout. Returns count of removed jobs."""
        now = datetime.utcnow()
        expired_jobs = []

        async with self._lock:
            for job_id, created_at in self._created_at.items():
                if now - created_at > self._job_timeout:
                    expired_jobs.append(job_id)

            for job_id in expired_jobs:
                del self._jobs[job_id]
                del self._created_at[job_id]

        if expired_jobs:
            logger.info(f"Cleaned up {len(expired_jobs)} expired jobs")

        return len(expired_jobs)

    async def get_user_jobs(self, user_id: str) -> list[JobInfo]:
        """Get all jobs for a specific user."""
        async with self._lock:
            return [job for job in self._jobs.values() if job.user_id == user_id]


# Singleton instance
_job_manager: Optional[JobManager] = None


@lru_cache
def get_job_manager() -> JobManager:
    """Get the singleton JobManager instance."""
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
