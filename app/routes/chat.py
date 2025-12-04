"""
Chat and agent routes for MelodyMind.

Provides endpoints for:
- Chat management (CRUD operations)
- Agent interactions (message processing)
- Streaming responses
- Image uploads for visual context
"""
import json
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.agents.music_agent import get_music_agent, MusicRecommendationAgent
from app.database import get_db
from app.models.chat import Chat, Message, MessageRole
from app.models.user import User
from app.schemas.agent import (
    AgentRequest,
    AgentResponse,
    AgentStreamChunk,
    ChatDetailResponse,
    ChatListResponse,
    ChatSummary,
    AgentMessage,
    UpdateChatRequest,
)
from app.services.image_storage import get_image_storage_service
from app.utils.dependencies import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/chats", tags=["chats"])


@router.get("", response_model=ChatListResponse)
async def list_chats(
    limit: int = Query(50, ge=1, le=100, description="Maximum chats to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ChatListResponse:
    """
    List all chats for the current user.
    
    Returns paginated list of chat summaries with message counts and previews.
    """
    # Get total count
    count_query = select(func.count(Chat.id)).where(Chat.user_id == current_user.id)
    total_result = await db.execute(count_query)
    total = total_result.scalar()
    
    # Get chats with message count
    query = (
        select(Chat)
        .where(Chat.user_id == current_user.id)
        .order_by(Chat.updated_at.desc())
        .offset(offset)
        .limit(limit)
        .options(selectinload(Chat.messages))
    )
    
    result = await db.execute(query)
    chats = result.scalars().all()
    
    # Build summaries
    summaries = []
    for chat in chats:
        messages = sorted(chat.messages, key=lambda m: m.created_at, reverse=True)
        last_message = messages[0] if messages else None
        
        summaries.append(
            ChatSummary(
                id=chat.id,
                title=chat.title,
                created_at=chat.created_at,
                updated_at=chat.updated_at,
                message_count=len(chat.messages),
                last_message_preview=last_message.content[:100] if last_message else None,
            )
        )
    
    return ChatListResponse(
        chats=summaries,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{chat_id}", response_model=ChatDetailResponse)
async def get_chat(
    chat_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ChatDetailResponse:
    """
    Get a specific chat with all messages.
    """
    from sqlalchemy.orm import selectinload
    from app.models.chat import Message as MessageModel
    from app.models.playlist import Playlist
    
    query = (
        select(Chat)
        .where(Chat.id == chat_id, Chat.user_id == current_user.id)
        .options(
            selectinload(Chat.messages).selectinload(MessageModel.playlist).selectinload(Playlist.songs)
        )
    )
    
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found",
        )
    
    # Sort messages by creation time
    messages = sorted(chat.messages, key=lambda m: m.created_at)
    
    # Helper function to convert playlist to GeneratedPlaylist
    def convert_playlist(playlist):
        if not playlist:
            return None
        from app.schemas.agent import GeneratedPlaylist, PlaylistSong
        return GeneratedPlaylist(
            id=playlist.id,
            title=playlist.title,
            description="",
            query="",
            songs=[
                PlaylistSong(
                    id=song.track_id,
                    title=song.title,
                    artist=song.artist,
                    album=song.album,
                    spotify_uri=f"spotify:track:{song.spotify_track_id}" if song.spotify_track_id else None,
                )
                for song in (playlist.songs or [])
            ],
        )
    
    return ChatDetailResponse(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        messages=[
            AgentMessage(
                role="user" if msg.role == MessageRole.USER else "assistant",
                content=msg.content,
                image_url=msg.image_url,
                playlist=convert_playlist(msg.playlist),
            )
            for msg in messages
        ],
    )


@router.patch("/{chat_id}", response_model=ChatDetailResponse)
async def update_chat(
    chat_id: UUID,
    request: UpdateChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ChatDetailResponse:
    """
    Update a chat (e.g., rename it).
    """
    query = (
        select(Chat)
        .where(Chat.id == chat_id, Chat.user_id == current_user.id)
        .options(selectinload(Chat.messages))
    )
    
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found",
        )
    
    if request.title is not None:
        chat.title = request.title
    
    await db.commit()
    await db.refresh(chat)
    
    messages = sorted(chat.messages, key=lambda m: m.created_at)
    
    return ChatDetailResponse(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        messages=[
            AgentMessage(
                role="user" if msg.role == MessageRole.USER else "assistant",
                content=msg.content,
                image_url=msg.image_url,
            )
            for msg in messages
        ],
    )


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(
    chat_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """
    Delete a chat and all its messages.
    """
    query = select(Chat).where(Chat.id == chat_id, Chat.user_id == current_user.id)
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found",
        )
    
    await db.delete(chat)
    await db.commit()
    
    logger.info("Chat deleted", chat_id=str(chat_id), user_id=str(current_user.id))


@router.post("/message", response_model=AgentResponse)
async def send_message(
    request: AgentRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    agent: MusicRecommendationAgent = Depends(get_music_agent),
) -> AgentResponse:
    """
    Send a message to the AI agent and get a response.
    
    The agent will:
    - Process the message with emotional intelligence
    - Optionally search the web for context
    - Generate a conversational response
    - Create a playlist if appropriate
    """
    # Validate chat belongs to user if provided
    if request.chat_id:
        query = select(Chat).where(
            Chat.id == request.chat_id,
            Chat.user_id == current_user.id,
        )
        result = await db.execute(query)
        if not result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat not found",
            )
    
    # Check if streaming is requested
    if request.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Use /message/stream endpoint for streaming responses",
        )
    
    try:
        response = await agent.process_message(
            user_message=request.message,
            user_id=current_user.id,
            db=db,
            chat_id=request.chat_id,
            mode=request.mode,
            include_web_search=request.include_web_search,
        )
        
        logger.info(
            "Agent response generated",
            chat_id=str(response.chat_id),
            has_playlist=response.playlist is not None,
            processing_time_ms=response.processing_time_ms,
        )
        
        return response
        
    except Exception as e:
        import traceback
        logger.error(
            "Agent processing failed",
            error=str(e),
            error_type=type(e).__name__,
            traceback=traceback.format_exc(),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process message",
        )


@router.post("/message/stream")
async def send_message_stream(
    request: AgentRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    agent: MusicRecommendationAgent = Depends(get_music_agent),
) -> StreamingResponse:
    """
    Send a message to the AI agent and get a streaming response.
    
    Returns a stream of Server-Sent Events (SSE) with:
    - text: Text chunks as they're generated
    - playlist: Generated playlist (if any)
    - done: Final event with chat_id
    """
    # Validate chat belongs to user if provided
    if request.chat_id:
        query = select(Chat).where(
            Chat.id == request.chat_id,
            Chat.user_id == current_user.id,
        )
        result = await db.execute(query)
        if not result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat not found",
            )
    
    async def event_generator():
        """Generate SSE events."""
        try:
            async for chunk in agent.process_message_stream(
                user_message=request.message,
                user_id=current_user.id,
                db=db,
                chat_id=request.chat_id,
                mode=request.mode,
                include_web_search=request.include_web_search,
            ):
                if chunk.type == "text":
                    yield f"data: {json.dumps({'type': 'text', 'content': chunk.content})}\n\n"
                elif chunk.type == "playlist":
                    playlist_data = chunk.playlist.model_dump() if chunk.playlist else None
                    yield f"data: {json.dumps({'type': 'playlist', 'playlist': playlist_data})}\n\n"
                elif chunk.type == "done":
                    yield f"data: {json.dumps({'type': 'done', 'chat_id': str(chunk.chat_id)})}\n\n"
            
        except Exception as e:
            logger.error("Streaming failed", error=str(e))
            yield f"data: {json.dumps({'type': 'error', 'message': 'Streaming failed'})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{chat_id}/clear", status_code=status.HTTP_204_NO_CONTENT)
async def clear_chat_messages(
    chat_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """
    Clear all messages from a chat while keeping the chat itself.
    """
    # Verify chat exists and belongs to user
    query = select(Chat).where(Chat.id == chat_id, Chat.user_id == current_user.id)
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found",
        )
    
    # Delete all messages in the chat
    delete_query = select(Message).where(Message.chat_id == chat_id)
    result = await db.execute(delete_query)
    messages = result.scalars().all()
    
    for msg in messages:
        await db.delete(msg)
    
    await db.commit()
    
    logger.info("Chat messages cleared", chat_id=str(chat_id))


@router.post("/{chat_id}/upload-image")
async def upload_image(
    chat_id: UUID,
    file: UploadFile = File(..., description="Image file to upload"),
    current_user = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Upload an image to a chat for visual context analysis.
    
    This endpoint:
    1. Validates the image file (type, size, format)
    2. Uploads to Cloudinary with optimization
    3. Creates a user message with the image URL
    4. Returns upload metadata for frontend use
    
    Args:
        chat_id: UUID of the chat to upload image to
        file: Image file (JPEG, PNG, WebP, max 10MB)
        current_user: Current authenticated user
        db: Database session
    
    Returns:
        Dictionary with image metadata and message info
    """
    # Verify chat exists and belongs to user
    query = select(Chat).where(Chat.id == chat_id, Chat.user_id == current_user.id)
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found"
        )
    
    # Upload image to storage service
    image_service = get_image_storage_service()
    try:
        upload_result = await image_service.upload_image(
            file=file,
            user_id=current_user.id,
            chat_id=chat_id
        )
        
        # Create message with image
        import json as json_lib
        message = Message(
            chat_id=chat_id,
            role=MessageRole.USER,
            content="",  # Empty content for image-only messages
            image_url=upload_result["original_url"],
            image_metadata=json_lib.dumps({
                "public_id": upload_result["public_id"],
                "thumbnail_url": upload_result.get("thumbnail_url"),
                "width": upload_result["width"],
                "height": upload_result["height"],
                "format": upload_result["format"],
                "size_bytes": upload_result["bytes"],
                "upload_timestamp": upload_result.get("upload_timestamp"),
            })
        )
        
        db.add(message)
        await db.commit()
        await db.refresh(message)
        
        # Update chat's updated_at timestamp
        from sqlalchemy import func
        chat.updated_at = func.now()
        await db.commit()
        
        logger.info(
            "Image uploaded successfully",
            chat_id=str(chat_id),
            user_id=str(current_user.id),
            message_id=str(message.id),
            image_url=upload_result["original_url"],
            size_bytes=upload_result["bytes"]
        )
        
        return {
            "message_id": str(message.id),
            "image_url": upload_result["original_url"],
            "thumbnail_url": upload_result.get("thumbnail_url"),
            "metadata": {
                "width": upload_result["width"],
                "height": upload_result["height"],
                "format": upload_result["format"],
                "size_bytes": upload_result["bytes"],
            },
            "upload_timestamp": upload_result.get("upload_timestamp"),
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions from the image service
        raise
    except Exception as e:
        logger.error(
            "Unexpected error uploading image",
            chat_id=str(chat_id),
            user_id=str(current_user.id),
            error=str(e),
            filename=file.filename
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload image"
        )


@router.post("/{chat_id}/upload-image-with-analysis")
async def upload_image_with_analysis(
    chat_id: UUID,
    file: UploadFile = File(..., description="Image file to upload"),
    caption: Optional[str] = Form(None, description="Optional caption/text message to accompany the image"),
    current_user = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Upload an image with optional caption and generate music recommendations.
    
    This endpoint:
    1. Validates and uploads the image file
    2. Analyzes the image for mood, sentiment, and visual content
    3. Processes the optional caption alongside image analysis
    4. Generates music recommendations based on visual and textual context
    5. Creates appropriate chat messages with image and response
    
    Args:
        chat_id: UUID of the chat to upload image to
        file: Image file (JPEG, PNG, WebP, max 10MB)
        caption: Optional text caption/description from user
        current_user: Current authenticated user
        db: Database session
    
    Returns:
        Dictionary with agent response and image metadata
    """
    # Verify chat exists and belongs to user
    query = select(Chat).where(Chat.id == chat_id, Chat.user_id == current_user.id)
    result = await db.execute(query)
    chat = result.scalar_one_or_none()
    
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat not found"
        )
    
    try:
        # Upload image to storage service
        image_service = get_image_storage_service()
        upload_result = await image_service.upload_image(
            file=file,
            user_id=current_user.id,
            chat_id=chat_id
        )
        
        # Process image with music agent
        from app.agents.music_agent import get_music_agent
        
        agent = get_music_agent()
        
        # Process the image message with the music agent
        agent_response = await agent.process_image_message(
            image_url=upload_result["original_url"],
            caption=caption,
            user_id=current_user.id,
            db=db,
            chat_id=chat_id,
            mode="text",  # Can be made configurable
            include_web_search=True,
            max_songs=10,
        )
        
        logger.info(
            "Image analyzed and processed successfully",
            chat_id=str(chat_id),
            user_id=str(current_user.id),
            image_url=upload_result["original_url"],
            has_caption=bool(caption),
            has_playlist=bool(agent_response.playlist),
            processing_time_ms=agent_response.processing_time_ms
        )
        
        # Build response with agent data and image metadata
        response_data = {
            "message": agent_response.message,
            "chat_id": str(agent_response.chat_id),
            "image_url": upload_result["original_url"],
            "thumbnail_url": upload_result.get("thumbnail_url"),
            "caption": caption,
            "processing_time_ms": agent_response.processing_time_ms,
            "image_metadata": {
                "width": upload_result["width"],
                "height": upload_result["height"],
                "format": upload_result["format"],
                "size_bytes": upload_result["bytes"],
                "public_id": upload_result["public_id"],
            },
        }
        
        # Add playlist if generated
        if agent_response.playlist:
            response_data["playlist"] = {
                "id": str(agent_response.playlist.id) if agent_response.playlist.id else None,
                "title": agent_response.playlist.title,
                "description": agent_response.playlist.description,
                "songs": [
                    {
                        "id": song.id,
                        "title": song.title,
                        "artist": song.artist,
                        "album": song.album,
                        "duration_ms": song.duration_ms,
                        "spotify_uri": song.spotify_uri,
                        "preview_url": song.preview_url,
                        "cover_image": song.cover_image,
                        "similarity_score": song.similarity_score,
                    }
                    for song in agent_response.playlist.songs
                ],
                "total_songs": len(agent_response.playlist.songs),
            }
        
        # Add web search results if available
        if agent_response.web_search_results:
            response_data["web_search_results"] = [
                {
                    "title": result.title,
                    "url": result.url,
                    "content": result.content[:200] + "..." if len(result.content) > 200 else result.content,
                }
                for result in agent_response.web_search_results
            ]
        
        return response_data
        
    except HTTPException:
        # Re-raise HTTP exceptions from the image service or agent
        raise
    except Exception as e:
        logger.error(
            "Unexpected error processing image with analysis",
            chat_id=str(chat_id),
            user_id=str(current_user.id),
            error=str(e),
            filename=file.filename,
            has_caption=bool(caption)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process image: {str(e)}"
        )
