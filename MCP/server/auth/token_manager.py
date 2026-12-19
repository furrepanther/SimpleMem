"""
Token management for authentication
"""

import jwt
import base64
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

from .models import User, TokenPayload


class TokenManager:
    """Manages JWT tokens and API key encryption"""

    _FERNNET_SALT = b"simplemem-fernet-v1"
    _PBKDF2_ITERATIONS = 480_000
    MEMFAB_SERVICE_USER_ID = "global"
    MEMFAB_SERVICE_TABLE_NAME = "mem_global"
    MEMFAB_SERVICE_PRINCIPAL = "memfab-service"

    def __init__(
        self,
        secret_key: str,
        encryption_key: str,
        algorithm: str = "HS256",
        expiration_days: int = 30,
    ):
        if not secret_key or len(secret_key) < 32:
            raise ValueError("JWT secret key must be at least 32 characters")
        self.secret_key = secret_key
        self.algorithm = algorithm
        self.expiration_days = expiration_days

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=self._FERNNET_SALT,
            iterations=self._PBKDF2_ITERATIONS,
        )
        key = base64.urlsafe_b64encode(kdf.derive(encryption_key.encode()))
        self.fernet = Fernet(key)

    def encrypt_api_key(self, api_key: str) -> str:
        """Encrypt an API key for storage"""
        return self.fernet.encrypt(api_key.encode()).decode()

    def decrypt_api_key(self, encrypted_key: str) -> str:
        """Decrypt a stored API key"""
        return self.fernet.decrypt(encrypted_key.encode()).decode()

    def generate_token(self, user: User) -> str:
        """Generate a normally expiring JWT for a non-service user."""
        if user.user_id == self.MEMFAB_SERVICE_USER_ID:
            raise ValueError(
                "Use generate_memfab_service_token for the reserved global principal"
            )
        expiration = datetime.now(timezone.utc) + timedelta(days=self.expiration_days)

        payload = TokenPayload(
            user_id=user.user_id,
            table_name=user.table_name,
            created_at=user.created_at.isoformat(),
            exp=int(expiration.timestamp()),
            token_version=int(user.token_version),
        )

        return jwt.encode(
            payload.to_dict(),
            self.secret_key,
            algorithm=self.algorithm,
        )

    def generate_memfab_service_token(self, user: User) -> str:
        """Generate the sole non-expiring, revocable Memory Fabric credential."""
        if user.user_id != self.MEMFAB_SERVICE_USER_ID:
            raise ValueError("Only the reserved global principal may receive this token")
        if user.table_name != self.MEMFAB_SERVICE_TABLE_NAME:
            raise ValueError("The reserved global principal has an invalid table")
        try:
            token_version = int(user.token_version)
        except (TypeError, ValueError) as exc:
            raise ValueError("The reserved global principal has an invalid token version") from exc
        if token_version < 0:
            raise ValueError("The reserved global principal has an invalid token version")

        payload = TokenPayload(
            user_id=user.user_id,
            table_name=user.table_name,
            created_at=user.created_at.isoformat(),
            exp=None,
            token_version=token_version,
            service_principal=self.MEMFAB_SERVICE_PRINCIPAL,
        )
        return jwt.encode(payload.to_dict(), self.secret_key, algorithm=self.algorithm)

    def verify_token(
        self, token: str
    ) -> Tuple[bool, Optional[TokenPayload], Optional[str]]:
        """
        Verify a JWT token

        Returns:
            Tuple of (is_valid, payload, error_message)
        """
        try:
            # Reject malformed expiration shapes before PyJWT's verified
            # decode, which otherwise raises a low-level conversion error for
            # values such as ``exp: null``. This unverified read can only
            # reject input; acceptance still requires the signed decode below.
            unverified = jwt.decode(
                token,
                options={
                    "verify_signature": False,
                    "verify_exp": False,
                    "verify_nbf": False,
                    "verify_iat": False,
                    "verify_iss": False,
                    "verify_aud": False,
                },
                algorithms=[self.algorithm],
            )
            if not isinstance(unverified, dict):
                return False, None, "Invalid token payload"
            if "exp" in unverified and (
                isinstance(unverified["exp"], bool)
                or not isinstance(unverified["exp"], int)
            ):
                return False, None, "Token expiration must be an integer"

            decoded = jwt.decode(
                token,
                self.secret_key,
                algorithms=[self.algorithm],
            )
            if not isinstance(decoded, dict):
                return False, None, "Invalid token payload"
            if "exp" in decoded:
                raw_exp = decoded["exp"]
                if isinstance(raw_exp, bool) or not isinstance(raw_exp, int):
                    return False, None, "Token expiration must be an integer"

            payload = TokenPayload.from_dict(decoded)
            if payload.service_principal is not None:
                if payload.service_principal != self.MEMFAB_SERVICE_PRINCIPAL:
                    return False, None, "Unknown service principal"
                if payload.user_id != self.MEMFAB_SERVICE_USER_ID:
                    return False, None, "Memory Fabric service token has an invalid principal"
                if payload.table_name != self.MEMFAB_SERVICE_TABLE_NAME:
                    return False, None, "Memory Fabric service token has an invalid table"
                if "exp" in decoded:
                    return False, None, "Memory Fabric service token must not expire"
            elif "exp" not in decoded or payload.exp is None:
                return False, None, "Token expiration is required"
            return True, payload, None

        except jwt.ExpiredSignatureError:
            return False, None, "Token has expired"
        except (jwt.InvalidTokenError, KeyError, TypeError, ValueError) as e:
            return False, None, f"Invalid token: {str(e)}"

    def refresh_token(self, token: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Refresh a valid token with new expiration

        Returns:
            Tuple of (new_token, error_message)
        """
        is_valid, payload, error = self.verify_token(token)
        if not is_valid:
            return None, error

        if (
            payload.service_principal == self.MEMFAB_SERVICE_PRINCIPAL
            or payload.user_id == self.MEMFAB_SERVICE_USER_ID
        ):
            if payload.table_name != self.MEMFAB_SERVICE_TABLE_NAME:
                return None, "Memory Fabric service token has an invalid table"
            service_payload = TokenPayload(
                user_id=payload.user_id,
                table_name=payload.table_name,
                created_at=payload.created_at,
                exp=None,
                token_version=int(payload.token_version),
                service_principal=self.MEMFAB_SERVICE_PRINCIPAL,
            )
            return (
                jwt.encode(
                    service_payload.to_dict(),
                    self.secret_key,
                    algorithm=self.algorithm,
                ),
                None,
            )

        # Create a normally expiring token with the same user information.
        expiration = datetime.now(timezone.utc) + timedelta(days=self.expiration_days)

        new_payload = TokenPayload(
            user_id=payload.user_id,
            table_name=payload.table_name,
            created_at=payload.created_at,
            exp=int(expiration.timestamp()),
            token_version=int(payload.token_version),
        )

        new_token = jwt.encode(
            new_payload.to_dict(),
            self.secret_key,
            algorithm=self.algorithm,
        )

        return new_token, None
