"""
Image storage service using Cloudinary.

Provides secure image upload, optimization, and URL generation
for user-uploaded images in chat messages.
"""
import asyncio
import io
import mimetypes
from typing import Dict, Optional, Tuple
from uuid import UUID

import cloudinary
import cloudinary.uploader
from PIL import Image
from fastapi import HTTPException, UploadFile

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class ImageStorageService:
    """Service for handling image uploads and storage via Cloudinary."""
    
    # Supported image formats
    ALLOWED_FORMATS = {"image/jpeg", "image/png", "image/webp"}
    
    # Maximum file size (10MB)
    MAX_FILE_SIZE = 10 * 1024 * 1024
    
    # Image processing settings
    DEFAULT_QUALITY = 80
    MAX_WIDTH = 1920
    MAX_HEIGHT = 1080
    THUMBNAIL_SIZE = 300

    # Retry settings for rate-limited uploads
    MAX_UPLOAD_RETRIES = 3
    RETRY_BASE_DELAY_SECONDS = 0.6
    
    def __init__(self):
        """Initialize Cloudinary configuration."""
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize Cloudinary with API credentials."""
        if self._initialized:
            return
        
        try:
            cloudinary.config(
                cloud_name=settings.cloudinary_cloud_name,
                api_key=settings.cloudinary_api_key,
                api_secret=settings.cloudinary_api_secret,
                secure=settings.cloudinary_secure,
            )
            self._initialized = True
            logger.info("Cloudinary image storage service initialized")
        except Exception as e:
            logger.error("Failed to initialize Cloudinary", error=str(e))
            raise HTTPException(
                status_code=500,
                detail="Image storage service unavailable"
            )
    
    async def validate_image(self, file: UploadFile) -> Tuple[bytes, str]:
        """
        Validate uploaded image file.
        
        Args:
            file: Uploaded file to validate
            
        Returns:
            Tuple of (file_content, content_type)
            
        Raises:
            HTTPException: If validation fails
        """
        # Check content type
        content_type = file.content_type
        if content_type not in self.ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format. Allowed: {', '.join(self.ALLOWED_FORMATS)}"
            )
        
        # Read file content
        content = await file.read()
        
        # Check file size
        if len(content) > self.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {self.MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        # Validate image format by trying to open with PIL
        try:
            with Image.open(io.BytesIO(content)) as img:
                # Verify it's a valid image
                img.verify()
                
                # Reset file pointer after verify
                await file.seek(0)
                content = await file.read()
                
                # Check image dimensions (optional warning)
                with Image.open(io.BytesIO(content)) as img:
                    width, height = img.size
                    logger.info(f"Image dimensions: {width}x{height}")
                    
        except Exception as e:
            logger.warning(f"Invalid image file: {e}")
            raise HTTPException(
                status_code=400,
                detail="Invalid image file"
            )
        
        return content, content_type
    
    async def upload_image(
        self,
        file: UploadFile,
        user_id: UUID,
        chat_id: Optional[UUID] = None,
    ) -> Dict[str, any]:
        """
        Upload image to Cloudinary with optimization.
        
        Args:
            file: Image file to upload
            user_id: ID of the user uploading
            chat_id: Optional chat ID for organization
            
        Returns:
            Dictionary with upload metadata including URLs
        """
        await self.initialize()
        
        # Validate the image
        content, content_type = await self.validate_image(file)
        
        try:
            # Generate unique public ID
            folder = f"melodymind/users/{user_id}"
            if chat_id:
                folder += f"/chats/{chat_id}"

            public_id_suffix = file.filename or "image"
            if "." in public_id_suffix:
                public_id_suffix = public_id_suffix.rsplit(".", 1)[0]

            upload_result = None
            for attempt in range(1, self.MAX_UPLOAD_RETRIES + 1):
                try:
                    # Upload with transformations
                    upload_result = cloudinary.uploader.upload(
                        content,
                        folder=folder,
                        public_id=public_id_suffix,
                        unique_filename=True,
                        overwrite=False,
                        resource_type="image",

                        # Image optimizations
                        quality=self.DEFAULT_QUALITY,
                        fetch_format="auto",
                        width=self.MAX_WIDTH,
                        height=self.MAX_HEIGHT,
                        crop="limit",

                        # Generate eager transformations
                        eager=[
                            {
                                "width": self.THUMBNAIL_SIZE,
                                "height": self.THUMBNAIL_SIZE,
                                "crop": "fill",
                                "quality": 70,
                                "format": "webp"
                            }
                        ],
                        eager_async=True,

                        # Metadata
                        context={
                            "user_id": str(user_id),
                            "chat_id": str(chat_id) if chat_id else None,
                            "upload_timestamp": str(int(__import__("time").time())),
                        }
                    )
                    break
                except Exception as e:
                    error_text = str(e)
                    is_rate_limited = "Too many concurrent requests" in error_text or "Slow down" in error_text
                    if not is_rate_limited or attempt == self.MAX_UPLOAD_RETRIES:
                        raise
                    delay_seconds = self.RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                    logger.warning(
                        "Cloudinary rate limit hit, retrying upload",
                        attempt=attempt,
                        delay_seconds=delay_seconds,
                        user_id=str(user_id),
                        filename=file.filename,
                    )
                    await asyncio.sleep(delay_seconds)

            if upload_result is None:
                raise RuntimeError("Cloudinary upload did not return a result")
            
            # Extract URLs
            original_url = upload_result["secure_url"]
            thumbnail_url = None
            
            if "eager" in upload_result and upload_result["eager"]:
                thumbnail_url = upload_result["eager"][0]["secure_url"]
            
            result = {
                "public_id": upload_result["public_id"],
                "version": upload_result["version"],
                "original_url": original_url,
                "thumbnail_url": thumbnail_url,
                "format": upload_result["format"],
                "width": upload_result["width"],
                "height": upload_result["height"],
                "bytes": upload_result["bytes"],
                "content_type": content_type,
                "upload_timestamp": upload_result.get("created_at"),
            }
            
            logger.info(
                "Image uploaded successfully",
                public_id=upload_result["public_id"],
                user_id=str(user_id),
                chat_id=str(chat_id) if chat_id else None,
                size_bytes=upload_result["bytes"],
            )
            
            return result
            
        except Exception as e:
            logger.error(
                "Failed to upload image to Cloudinary",
                error=str(e),
                user_id=str(user_id),
                filename=file.filename,
            )
            raise HTTPException(
                status_code=500,
                detail="Failed to upload image"
            )
    
    async def delete_image(self, public_id: str) -> bool:
        """
        Delete image from Cloudinary.
        
        Args:
            public_id: Cloudinary public ID of the image
            
        Returns:
            True if deleted successfully, False otherwise
        """
        await self.initialize()
        
        try:
            result = cloudinary.uploader.destroy(public_id)
            success = result.get("result") == "ok"
            
            if success:
                logger.info("Image deleted successfully", public_id=public_id)
            else:
                logger.warning("Failed to delete image", public_id=public_id, result=result)
                
            return success
            
        except Exception as e:
            logger.error("Error deleting image", public_id=public_id, error=str(e))
            return False
    
    def get_optimized_url(
        self,
        public_id: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        quality: Optional[int] = None,
        format: Optional[str] = None,
    ) -> str:
        """
        Generate optimized image URL with transformations.
        
        Args:
            public_id: Cloudinary public ID
            width: Target width
            height: Target height
            quality: Image quality (1-100)
            format: Output format (auto, webp, jpg, png)
            
        Returns:
            Optimized image URL
        """
        transformations = []
        
        if width or height:
            transform = {"crop": "limit"}
            if width:
                transform["width"] = width
            if height:
                transform["height"] = height
            transformations.append(transform)
        
        if quality:
            transformations.append({"quality": quality})
        
        if format:
            transformations.append({"fetch_format": format})
        
        return cloudinary.utils.cloudinary_url(
            public_id,
            transformation=transformations,
            secure=True,
        )[0]


# Global service instance
_image_storage_service: Optional[ImageStorageService] = None


def get_image_storage_service() -> ImageStorageService:
    """Get the global image storage service instance."""
    global _image_storage_service
    if _image_storage_service is None:
        _image_storage_service = ImageStorageService()
    return _image_storage_service