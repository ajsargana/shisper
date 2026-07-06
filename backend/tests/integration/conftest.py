import pytest

from app.db import session as db_session


@pytest.fixture(autouse=True)
async def _fresh_engine_per_test():
    """`get_engine`/`get_sessionmaker` are `@lru_cache`'d, which is correct for
    the app's single long-lived event loop in production — but pytest-asyncio
    gives each test function its own event loop by default, and asyncpg
    connections can't be reused across loops ("attached to a different loop").
    Clear the cache before/after each test so every test gets a pool bound to
    its own loop."""
    db_session.get_engine.cache_clear()
    db_session.get_sessionmaker.cache_clear()
    yield
    engine = db_session.get_engine()
    await engine.dispose()
    db_session.get_engine.cache_clear()
    db_session.get_sessionmaker.cache_clear()
