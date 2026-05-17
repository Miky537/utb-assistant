import pytest


@pytest.fixture(scope="session", autouse=True)
def _warm_intent_vec_cache():
    # _get_intent_vec uses a thread-local, so monkeypatch spies installed later
    # don't see stale encode calls for already-cached queries.
    try:
        from backend.intent import _get_intent_vec
        _get_intent_vec("uredni hodiny")
    except Exception:
        pass
