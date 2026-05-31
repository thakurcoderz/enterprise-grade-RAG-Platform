"""Shared pytest fixtures."""

from __future__ import annotations

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from ragplatform.api.app import create_app
from ragplatform.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(env="development", log_level="WARNING")


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI):
    """An httpx async client wired to the app with lifespan events run."""
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            yield ac
