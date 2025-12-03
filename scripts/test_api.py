"""
MelodyMind API Testing Script

A comprehensive testing script for all MelodyMind backend endpoints.
Run this script to test the API endpoints and verify the backend is working correctly.

Usage:
    python scripts/test_api.py [--base-url URL] [--verbose]

Notes:
    - Some endpoints require valid API keys to be configured:
      * Send Message: Requires GOOGLE_API_KEY or GROQ_API_KEY for LLM
      * Spotify endpoints: Requires SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET
      * Voice Session: Requires GROQ_API_KEY for TTS
    - Ensure the server is running before executing tests
    - The server must be restarted after code changes for them to take effect
"""
import argparse
import asyncio
import base64
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TestConfig:
    """Test configuration."""
    base_url: str = "http://localhost:8000"
    verbose: bool = False
    timeout: float = 60.0
    
    # Test user credentials
    test_email: str = "testuser@melodymind.example.com"
    test_username: str = "testuser"
    test_password: str = "TestPassword123!"
    

@dataclass
class TestResult:
    """Result of a single test."""
    name: str
    passed: bool
    message: str = ""
    duration_ms: float = 0.0
    response_data: Optional[Dict] = None


@dataclass
class TestContext:
    """Shared context between tests."""
    access_token: Optional[str] = None
    refresh_token: Optional[str] = None
    user_id: Optional[str] = None
    chat_id: Optional[str] = None
    playlist_id: Optional[str] = None
    results: List[TestResult] = field(default_factory=list)


# ============================================================================
# Helper Functions
# ============================================================================

def print_colored(text: str, color: str = "white") -> None:
    """Print colored text to console."""
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "white": "\033[97m",
        "reset": "\033[0m",
    }
    print(f"{colors.get(color, '')}{text}{colors['reset']}")


def print_section(title: str) -> None:
    """Print a section header."""
    print()
    print_colored("=" * 60, "cyan")
    print_colored(f"  {title}", "cyan")
    print_colored("=" * 60, "cyan")


def print_test_result(result: TestResult, verbose: bool = False) -> None:
    """Print a test result."""
    status = "✓ PASS" if result.passed else "✗ FAIL"
    color = "green" if result.passed else "red"
    
    print_colored(f"  {status}: {result.name} ({result.duration_ms:.0f}ms)", color)
    
    if not result.passed or verbose:
        if result.message:
            print_colored(f"         Message: {result.message}", "yellow")
        if verbose and result.response_data:
            print_colored(f"         Response: {json.dumps(result.response_data, indent=2)[:500]}", "white")


async def make_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: Optional[Dict] = None,
    json_data: Optional[Dict] = None,
    data: Optional[Dict] = None,
    files: Optional[Dict] = None,
    params: Optional[Dict] = None,
) -> httpx.Response:
    """Make an HTTP request with error handling."""
    kwargs = {
        "method": method,
        "url": url,
        "headers": headers or {},
    }
    
    if json_data:
        kwargs["json"] = json_data
    if data:
        kwargs["data"] = data
    if files:
        kwargs["files"] = files
    if params:
        kwargs["params"] = params
    
    return await client.request(**kwargs)


# ============================================================================
# Test Functions - Health Endpoints
# ============================================================================

async def test_health_check(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test basic health check endpoint."""
    start = time.time()
    try:
        response = await client.get(f"{config.base_url}/api/health")
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "healthy":
                return TestResult(
                    name="Health Check",
                    passed=True,
                    duration_ms=duration,
                    response_data=data,
                )
            return TestResult(
                name="Health Check",
                passed=False,
                message=f"Unexpected status: {data.get('status')}",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Health Check",
            passed=False,
            message=f"HTTP {response.status_code}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Health Check",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_readiness_check(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test readiness check endpoint (verifies database connectivity)."""
    start = time.time()
    try:
        response = await client.get(f"{config.base_url}/api/health/ready")
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "ready":
                return TestResult(
                    name="Readiness Check",
                    passed=True,
                    duration_ms=duration,
                    response_data=data,
                )
            return TestResult(
                name="Readiness Check",
                passed=False,
                message=f"Not ready: {data}",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Readiness Check",
            passed=False,
            message=f"HTTP {response.status_code}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Readiness Check",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Functions - Authentication Endpoints
# ============================================================================

async def test_register_user(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test user registration."""
    start = time.time()
    try:
        response = await client.post(
            f"{config.base_url}/api/auth/register",
            json={
                "email": config.test_email,
                "username": config.test_username,
                "password": config.test_password,
            },
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 201:
            data = response.json()
            ctx.access_token = data.get("access_token")
            ctx.refresh_token = data.get("refresh_token")
            ctx.user_id = data.get("user", {}).get("id")
            return TestResult(
                name="User Registration",
                passed=True,
                duration_ms=duration,
                response_data={"user_id": ctx.user_id},
            )
        elif response.status_code == 400:
            # User might already exist, try login instead
            return TestResult(
                name="User Registration",
                passed=True,
                message="User already exists (will test login instead)",
                duration_ms=duration,
            )
        return TestResult(
            name="User Registration",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="User Registration",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_login(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test user login."""
    start = time.time()
    try:
        response = await client.post(
            f"{config.base_url}/api/auth/login",
            json={
                "email": config.test_email,
                "password": config.test_password,
            },
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            ctx.access_token = data.get("access_token")
            ctx.refresh_token = data.get("refresh_token")
            ctx.user_id = data.get("user", {}).get("id")
            return TestResult(
                name="User Login",
                passed=True,
                duration_ms=duration,
                response_data={"user_id": ctx.user_id},
            )
        return TestResult(
            name="User Login",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="User Login",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_get_current_user(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test getting current user info."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Get Current User",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.get(
            f"{config.base_url}/api/auth/me",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            return TestResult(
                name="Get Current User",
                passed=True,
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Get Current User",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Get Current User",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_refresh_token(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test token refresh."""
    start = time.time()
    if not ctx.refresh_token:
        return TestResult(
            name="Refresh Token",
            passed=False,
            message="No refresh token available",
            duration_ms=0,
        )
    
    try:
        response = await client.post(
            f"{config.base_url}/api/auth/refresh",
            json={"refresh_token": ctx.refresh_token},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            ctx.access_token = data.get("access_token")
            ctx.refresh_token = data.get("refresh_token")
            return TestResult(
                name="Refresh Token",
                passed=True,
                duration_ms=duration,
            )
        return TestResult(
            name="Refresh Token",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Refresh Token",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Functions - Search Endpoints
# ============================================================================

async def test_search_health(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test search service health."""
    start = time.time()
    try:
        response = await client.get(f"{config.base_url}/api/search/health")
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            return TestResult(
                name="Search Service Health",
                passed=True,
                duration_ms=duration,
                response_data=data,
            )
        elif response.status_code == 503:
            return TestResult(
                name="Search Service Health",
                passed=False,
                message="Search service unavailable (check Pinecone/embedding service)",
                duration_ms=duration,
            )
        return TestResult(
            name="Search Service Health",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Search Service Health",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_music_search(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test music search endpoint."""
    start = time.time()
    try:
        response = await client.post(
            f"{config.base_url}/api/search",
            json={
                "query": "upbeat happy songs for a party",
                "limit": 5,
            },
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            result_count = len(data.get("results", []))
            return TestResult(
                name="Music Search",
                passed=True,
                message=f"Found {result_count} results",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Music Search",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Music Search",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Functions - Chat Endpoints
# ============================================================================

async def test_list_chats(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test listing chats."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="List Chats",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.get(
            f"{config.base_url}/api/chats",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            chat_count = len(data.get("chats", []))
            # Store first chat ID if available
            if data.get("chats"):
                ctx.chat_id = data["chats"][0].get("id")
            return TestResult(
                name="List Chats",
                passed=True,
                message=f"Found {chat_count} chats",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="List Chats",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="List Chats",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_send_message(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test sending a message to the AI agent."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Send Message",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.post(
            f"{config.base_url}/api/chats/message",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
            json={
                "message": "I'm feeling happy today, suggest some upbeat songs!",
                "mode": "text",
                "include_web_search": False,
                "stream": False,
            },
            timeout=60.0,  # Agent might take time
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            ctx.chat_id = data.get("chat_id")
            has_playlist = data.get("playlist") is not None
            return TestResult(
                name="Send Message",
                passed=True,
                message=f"Chat ID: {ctx.chat_id}, Has playlist: {has_playlist}",
                duration_ms=duration,
                response_data={"chat_id": ctx.chat_id, "has_playlist": has_playlist},
            )
        return TestResult(
            name="Send Message",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text[:200]}",
            duration_ms=duration,
        )
    except httpx.TimeoutException:
        return TestResult(
            name="Send Message",
            passed=False,
            message="Request timed out (agent processing took too long)",
            duration_ms=(time.time() - start) * 1000,
        )
    except Exception as e:
        return TestResult(
            name="Send Message",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_get_chat(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test getting a specific chat."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Get Chat",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    if not ctx.chat_id:
        return TestResult(
            name="Get Chat",
            passed=False,
            message="No chat ID available (send a message first)",
            duration_ms=0,
        )
    
    try:
        response = await client.get(
            f"{config.base_url}/api/chats/{ctx.chat_id}",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            message_count = len(data.get("messages", []))
            return TestResult(
                name="Get Chat",
                passed=True,
                message=f"{message_count} messages in chat",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Get Chat",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Get Chat",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_update_chat(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test updating a chat title."""
    start = time.time()
    if not ctx.access_token or not ctx.chat_id:
        return TestResult(
            name="Update Chat",
            passed=False,
            message="No access token or chat ID available",
            duration_ms=0,
        )
    
    try:
        response = await client.patch(
            f"{config.base_url}/api/chats/{ctx.chat_id}",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
            json={"title": "Test Chat - Updated"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            return TestResult(
                name="Update Chat",
                passed=True,
                message=f"Title updated to: {data.get('title')}",
                duration_ms=duration,
            )
        return TestResult(
            name="Update Chat",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Update Chat",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Functions - Voice Endpoints
# ============================================================================

async def test_voice_capabilities(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test voice capabilities endpoint."""
    start = time.time()
    try:
        response = await client.get(f"{config.base_url}/api/voice/capabilities")
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            return TestResult(
                name="Voice Capabilities",
                passed=True,
                message=f"STT: {data.get('stt_available')}, TTS: {data.get('tts_available')}",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Voice Capabilities",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Voice Capabilities",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_start_voice_session(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test starting a voice session."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Start Voice Session",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.post(
            f"{config.base_url}/api/voice/session/start",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
            json={"voice_persona": "friendly"},
            timeout=30.0,
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            session_id = data.get("session_id")
            has_greeting = bool(data.get("greeting_text"))
            return TestResult(
                name="Start Voice Session",
                passed=True,
                message=f"Session: {session_id}, Has greeting: {has_greeting}",
                duration_ms=duration,
                response_data={"session_id": session_id},
            )
        return TestResult(
            name="Start Voice Session",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Start Voice Session",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Functions - Spotify Endpoints
# ============================================================================

async def test_spotify_status(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test Spotify connection status."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Spotify Status",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.get(
            f"{config.base_url}/api/spotify/status",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            connected = data.get("connected", False)
            return TestResult(
                name="Spotify Status",
                passed=True,
                message=f"Connected: {connected}",
                duration_ms=duration,
                response_data=data,
            )
        return TestResult(
            name="Spotify Status",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Spotify Status",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


async def test_spotify_connect(client: httpx.AsyncClient, config: TestConfig, ctx: TestContext) -> TestResult:
    """Test Spotify OAuth initialization."""
    start = time.time()
    if not ctx.access_token:
        return TestResult(
            name="Spotify Connect",
            passed=False,
            message="No access token available",
            duration_ms=0,
        )
    
    try:
        response = await client.get(
            f"{config.base_url}/api/spotify/connect",
            headers={"Authorization": f"Bearer {ctx.access_token}"},
        )
        duration = (time.time() - start) * 1000
        
        if response.status_code == 200:
            data = response.json()
            has_auth_url = bool(data.get("authorization_url"))
            return TestResult(
                name="Spotify Connect",
                passed=True,
                message=f"Got authorization URL: {has_auth_url}",
                duration_ms=duration,
            )
        return TestResult(
            name="Spotify Connect",
            passed=False,
            message=f"HTTP {response.status_code}: {response.text}",
            duration_ms=duration,
        )
    except Exception as e:
        return TestResult(
            name="Spotify Connect",
            passed=False,
            message=str(e),
            duration_ms=(time.time() - start) * 1000,
        )


# ============================================================================
# Test Runner
# ============================================================================

async def run_tests(config: TestConfig) -> None:
    """Run all tests."""
    ctx = TestContext()
    
    async with httpx.AsyncClient(timeout=config.timeout) as client:
        
        # Health Tests
        print_section("Health Endpoints")
        
        result = await test_health_check(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_readiness_check(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # Authentication Tests
        print_section("Authentication Endpoints")
        
        result = await test_register_user(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # If registration says user exists, login
        if not ctx.access_token:
            result = await test_login(client, config, ctx)
            ctx.results.append(result)
            print_test_result(result, config.verbose)
        
        result = await test_get_current_user(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_refresh_token(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # Search Tests
        print_section("Search Endpoints")
        
        result = await test_search_health(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_music_search(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # Chat Tests
        print_section("Chat Endpoints")
        
        result = await test_list_chats(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_send_message(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_get_chat(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_update_chat(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # Voice Tests
        print_section("Voice Endpoints")
        
        result = await test_voice_capabilities(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_start_voice_session(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        # Spotify Tests
        print_section("Spotify Endpoints")
        
        result = await test_spotify_status(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
        
        result = await test_spotify_connect(client, config, ctx)
        ctx.results.append(result)
        print_test_result(result, config.verbose)
    
    # Print Summary
    print_section("Test Summary")
    
    passed = sum(1 for r in ctx.results if r.passed)
    failed = sum(1 for r in ctx.results if not r.passed)
    total = len(ctx.results)
    
    print_colored(f"  Total: {total}", "white")
    print_colored(f"  Passed: {passed}", "green")
    print_colored(f"  Failed: {failed}", "red" if failed > 0 else "white")
    
    if failed > 0:
        print()
        print_colored("  Failed Tests:", "red")
        for r in ctx.results:
            if not r.passed:
                print_colored(f"    - {r.name}: {r.message}", "yellow")
    
    print()
    
    # Return exit code
    return 0 if failed == 0 else 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Test MelodyMind API endpoints")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show verbose output including response data",
    )
    parser.add_argument(
        "--email",
        default="testuser@melodymind.example.com",
        help="Test user email",
    )
    parser.add_argument(
        "--password",
        default="TestPassword123!",
        help="Test user password",
    )
    
    args = parser.parse_args()
    
    config = TestConfig(
        base_url=args.base_url,
        verbose=args.verbose,
        test_email=args.email,
        test_password=args.password,
    )
    
    print_colored("\n🎵 MelodyMind API Test Suite 🎵", "magenta")
    print_colored(f"   Testing: {config.base_url}\n", "white")
    
    exit_code = asyncio.run(run_tests(config))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
