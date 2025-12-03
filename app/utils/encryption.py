"""
Encryption utilities for securely storing sensitive data like API tokens.
Uses Fernet symmetric encryption.
"""
from cryptography.fernet import Fernet, InvalidToken

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def get_fernet() -> Fernet:
    """Get Fernet instance with encryption key from settings."""
    return Fernet(settings.encryption_key.encode())


def encrypt_token(token: str) -> str:
    """
    Encrypt a token for secure storage.
    
    Args:
        token: Plain text token to encrypt
        
    Returns:
        Encrypted token as base64 string
    """
    fernet = get_fernet()
    encrypted = fernet.encrypt(token.encode())
    return encrypted.decode()


def decrypt_token(encrypted_token: str) -> str:
    """
    Decrypt an encrypted token.
    
    Args:
        encrypted_token: Base64 encoded encrypted token
        
    Returns:
        Decrypted plain text token
        
    Raises:
        ValueError: If decryption fails (invalid key or corrupted data)
    """
    try:
        fernet = get_fernet()
        decrypted = fernet.decrypt(encrypted_token.encode())
        return decrypted.decode()
    except InvalidToken:
        logger.error("Failed to decrypt token - invalid key or corrupted data")
        raise ValueError("Failed to decrypt token")
    except Exception as e:
        logger.error("Unexpected error during decryption", error=str(e))
        raise ValueError(f"Decryption error: {str(e)}")


def generate_encryption_key() -> str:
    """
    Generate a new Fernet encryption key.
    
    Use this once during initial setup to generate the ENCRYPTION_KEY
    environment variable value.
    
    Returns:
        Base64 encoded encryption key
    """
    return Fernet.generate_key().decode()
