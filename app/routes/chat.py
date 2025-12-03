"""
Chat and agent routes for MelodyMind.

Provides endpoints for:
- Chat management (CRUD operations)
- Agent interactions (message processing)
- Streaming responses
"""
import json
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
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
