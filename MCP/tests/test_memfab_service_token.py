import asyncio
import importlib
import json
from datetime import datetime, timezone

import jwt
import pytest
from fastapi import HTTPException

from server.auth.models import User
from server.auth.token_manager import TokenManager


SECRET = "memfab-service-test-secret-with-at-least-thirty-two-bytes"
ENCRYPTION_KEY = "memfab-service-encryption-test-key"


def _manager(*, expiration_days: int = 30) -> TokenManager:
    return TokenManager(
        secret_key=SECRET,
        encryption_key=ENCRYPTION_KEY,
        expiration_days=expiration_days,
    )


def _user(
    user_id: str = "global",
    *,
    table_name: str | None = None,
    token_version: int = 0,
) -> User:
    return User(
        user_id=user_id,
        table_name=table_name or f"mem_{user_id}",
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        token_version=token_version,
    )


def _claims(token: str) -> dict:
    return jwt.decode(
        token,
        SECRET,
        algorithms=["HS256"],
        options={"verify_exp": False},
    )


def _http_server(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET_KEY", SECRET)
    monkeypatch.setenv("ENCRYPTION_KEY", ENCRYPTION_KEY)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    from server import http_server

    http_server.get_settings.cache_clear()
    return importlib.reload(http_server)


def test_memfab_service_token_has_no_exp_and_uses_reserved_principal() -> None:
    manager = _manager()
    token = manager.generate_memfab_service_token(
        _user(table_name="mem_global", token_version=7)
    )

    claims = _claims(token)
    valid, payload, error = manager.verify_token(token)

    assert "exp" not in claims
    assert claims["user_id"] == "global"
    assert claims["table_name"] == "mem_global"
    assert claims["token_version"] == 7
    assert claims["service_principal"] == "memfab-service"
    assert valid is True
    assert error is None
    assert payload is not None
    assert payload.exp is None


def test_service_token_issuance_is_limited_to_exact_global_principal() -> None:
    manager = _manager()

    with pytest.raises(ValueError, match="reserved global"):
        manager.generate_memfab_service_token(_user("ordinary-user"))
    with pytest.raises(ValueError, match="invalid table"):
        manager.generate_memfab_service_token(
            _user(table_name="mem_wrong_table")
        )
    with pytest.raises(ValueError, match="generate_memfab_service_token"):
        manager.generate_token(_user(table_name="mem_global"))


@pytest.mark.parametrize(
    "claims, expected_error",
    [
        (
            {
                "user_id": "ordinary-user",
                "table_name": "mem_ordinary-user",
                "service_principal": "memfab-service",
            },
            "invalid principal",
        ),
        (
            {
                "user_id": "global",
                "table_name": "mem_wrong_table",
                "service_principal": "memfab-service",
            },
            "invalid table",
        ),
        (
            {
                "user_id": "global",
                "table_name": "mem_global",
                "service_principal": "memfab-service",
                "exp": 2_000_000_000,
            },
            "must not expire",
        ),
        (
            {
                "user_id": "ordinary-user",
                "table_name": "mem_ordinary-user",
            },
            "expiration is required",
        ),
        (
            {
                "user_id": "ordinary-user",
                "table_name": "mem_ordinary-user",
                "exp": None,
            },
            "expiration must be an integer",
        ),
    ],
)
def test_verify_rejects_malformed_or_unscoped_nonexpiring_tokens(
    claims: dict, expected_error: str
) -> None:
    claims = {
        "created_at": "2026-01-01T00:00:00",
        "token_version": 0,
        **claims,
    }
    token = jwt.encode(claims, SECRET, algorithm="HS256")

    valid, payload, error = _manager().verify_token(token)

    assert valid is False
    assert payload is None
    assert error is not None
    assert expected_error in error


def test_ordinary_user_tokens_remain_expiring() -> None:
    manager = _manager(expiration_days=-1)
    token = manager.generate_token(_user("ordinary-user"))

    valid, payload, error = manager.verify_token(token)

    assert valid is False
    assert payload is None
    assert error == "Token has expired"


def test_refresh_upgrades_legacy_global_token_to_nonexpiring_service_token() -> None:
    manager = _manager()
    legacy = jwt.encode(
        {
            "user_id": "global",
            "table_name": "mem_global",
            "created_at": "2026-01-01T00:00:00",
            "exp": 2_000_000_000,
            "token_version": 3,
        },
        SECRET,
        algorithm="HS256",
    )

    refreshed, error = manager.refresh_token(legacy)

    assert error is None
    assert refreshed is not None
    claims = _claims(refreshed)
    assert "exp" not in claims
    assert claims["user_id"] == "global"
    assert claims["table_name"] == "mem_global"
    assert claims["token_version"] == 3
    assert claims["service_principal"] == "memfab-service"


def test_refresh_keeps_ordinary_user_tokens_expiring() -> None:
    manager = _manager()
    original = manager.generate_token(_user("ordinary-user"))

    refreshed, error = manager.refresh_token(original)

    assert error is None
    assert refreshed is not None
    claims = _claims(refreshed)
    assert isinstance(claims.get("exp"), int)
    assert "service_principal" not in claims


def test_http_refresh_migrates_global_token_and_preserves_user_expiry(
    monkeypatch, tmp_path
) -> None:
    http_server = _http_server(monkeypatch, tmp_path)
    manager = _manager()
    global_user = _user(table_name="mem_global", token_version=4)
    ordinary_user = _user("ordinary-user")
    monkeypatch.setattr(http_server, "token_manager", manager)
    monkeypatch.setattr(
        http_server,
        "user_store",
        type(
            "UserStoreStub",
            (),
            {"get_user": lambda _self, uid: {"global": global_user, "ordinary-user": ordinary_user}.get(uid)},
        )(),
    )

    legacy_global = jwt.encode(
        {
            "user_id": "global",
            "table_name": "mem_global",
            "created_at": global_user.created_at.isoformat(),
            "exp": 2_000_000_000,
            "token_version": global_user.token_version,
        },
        SECRET,
        algorithm="HS256",
    )
    global_response = asyncio.run(http_server.refresh_token(f"Bearer {legacy_global}"))
    normal_response = asyncio.run(
        http_server.refresh_token(f"Bearer {manager.generate_token(ordinary_user)}")
    )

    global_claims = _claims(global_response["token"])
    normal_claims = _claims(normal_response["token"])
    assert "exp" not in global_claims
    assert global_claims["service_principal"] == "memfab-service"
    assert isinstance(normal_claims.get("exp"), int)
    assert "service_principal" not in normal_claims


def test_http_refresh_rejects_revoked_global_service_token(monkeypatch, tmp_path) -> None:
    http_server = _http_server(monkeypatch, tmp_path)
    manager = _manager()
    user = _user(table_name="mem_global")
    token = manager.generate_memfab_service_token(user)
    user.token_version += 1
    monkeypatch.setattr(http_server, "token_manager", manager)
    monkeypatch.setattr(
        http_server,
        "user_store",
        type("UserStoreStub", (), {"get_user": lambda _self, _uid: user})(),
    )

    with pytest.raises(HTTPException) as raised:
        asyncio.run(http_server.refresh_token(f"Bearer {token}"))

    assert raised.value.status_code == 401
    assert raised.value.detail == "Token has been revoked"


@pytest.mark.parametrize("user_id", ["global", "ordinary-user"])
def test_http_key_rotation_preserves_the_credential_lifetime(
    monkeypatch, tmp_path, user_id: str
) -> None:
    http_server = _http_server(monkeypatch, tmp_path)
    manager = _manager()
    table_name = "mem_global" if user_id == "global" else "mem_ordinary-user"
    user = _user(user_id, table_name=table_name)
    user.openrouter_api_key_encrypted = manager.encrypt_api_key("old-local-key")
    token = (
        manager.generate_memfab_service_token(user)
        if user_id == "global"
        else manager.generate_token(user)
    )

    class Store:
        def get_user(self, requested_user_id):
            return user if requested_user_id == user.user_id else None

        def rotate_api_key(self, requested_user_id, encrypted_api_key):
            if requested_user_id != user.user_id:
                return False
            user.openrouter_api_key_encrypted = encrypted_api_key
            user.token_version += 1
            return True

    class FakeRequest:
        async def stream(self):
            yield json.dumps({"openrouter_api_key": "replacement-local-key"}).encode()

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def verify_api_key(self):
            return True, None

        async def close(self):
            return None

    store = Store()
    monkeypatch.setattr(http_server, "token_manager", manager)
    monkeypatch.setattr(http_server, "user_store", store)
    monkeypatch.setattr(http_server, "OpenRouterClient", FakeClient)

    response = asyncio.run(
        http_server.rotate_api_key(
            FakeRequest(),
            authorization=f"Bearer {token}",
        )
    )
    claims = _claims(response["token"])

    assert response["success"] is True
    assert response["user_id"] == user_id
    assert claims["token_version"] == 1
    if user_id == "global":
        assert "exp" not in claims
        assert claims["service_principal"] == "memfab-service"
    else:
        assert isinstance(claims.get("exp"), int)
        assert "service_principal" not in claims
