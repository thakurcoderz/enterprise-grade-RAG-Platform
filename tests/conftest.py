"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.api.app import create_app
from rag.api.auth import Principal, sign_token
from rag.config import SecuritySettings, Settings

TEST_TOKEN_SECRET = "test-secret-please-ignore"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        env="development",
        log_level="WARNING",
        security=SecuritySettings(auth_required=True, token_secret=TEST_TOKEN_SECRET),
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    # build_context=False keeps the lifespan from opening real OpenRouter/Pinecone/PG.
    return create_app(settings, build_context=False)


def auth_headers(
    *, tenant_id: str = "default", roles: list[str] | None = None, is_admin: bool = False
) -> dict[str, str]:
    """Mint a signed bearer token for tests with the shared test secret."""
    principal = Principal(
        subject="test-user", tenant_id=tenant_id, roles=roles or [], is_admin=is_admin
    )
    token = sign_token(principal, TEST_TOKEN_SECRET, ttl_seconds=3600)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """An httpx async client wired to the app with lifespan events run."""
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            yield ac


def _ensure_docker_env() -> None:
    """Point testcontainers at the active Docker context socket if not already set.

    Docker Desktop / OrbStack often expose the daemon at a non-default socket path that
    the docker-py SDK won't find on its own. We resolve it from ``docker context`` so a
    plain ``pytest`` run works without the developer exporting ``DOCKER_HOST`` manually.
    """
    import os
    import subprocess

    # Container is torn down explicitly in the fixture, so ryuk isn't required and its
    # socket-mount can fail on non-standard socket paths.
    os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")
    if os.environ.get("DOCKER_HOST"):
        return
    try:
        host = subprocess.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - docker CLI absent
        return
    if host:
        os.environ["DOCKER_HOST"] = host


@pytest.fixture(scope="session")
def postgres_dsn() -> Iterator[str]:
    """Start a throwaway Postgres via testcontainers; skip if Docker is unavailable."""
    _ensure_docker_env()
    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError:  # pragma: no cover
        pytest.skip("testcontainers not installed")

    try:
        container = PostgresContainer("postgres:16-alpine", driver="asyncpg")
        container.start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Docker/Postgres unavailable: {exc}")

    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    """Start a throwaway Redis via testcontainers; skip if Docker is unavailable."""
    _ensure_docker_env()
    try:
        from testcontainers.redis import RedisContainer
    except ImportError:  # pragma: no cover
        pytest.skip("testcontainers[redis] not installed")

    try:
        container = RedisContainer("redis:7-alpine")
        container.start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Docker/Redis unavailable: {exc}")

    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        yield f"redis://{host}:{port}/0"
    finally:
        container.stop()


@pytest.fixture
async def pg_session_factory(
    postgres_dsn: str,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Create the schema on a fresh database and yield an async session factory."""
    from rag.db import models  # noqa: F401  (register tables on Base.metadata)
    from rag.db.base import Base, create_engine, create_session_factory

    engine = create_engine(postgres_dsn)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield create_session_factory(engine)
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()
