"""Rate limiter tests."""

from app.middleware.rate_limit import _InMemoryStore, RateLimiter


class TestRateLimiter:
    def test_allows_within_limit(self):
        limiter = RateLimiter(max_requests=5, window_seconds=60)
        key = "test-client"
        for _ in range(5):
            result = limiter.check(key)
            assert result.allowed is True

    def test_blocks_over_limit(self):
        limiter = RateLimiter(max_requests=3, window_seconds=60)
        key = "test-client-over"
        for _ in range(3):
            assert limiter.check(key).allowed is True
        assert limiter.check(key).allowed is False

    def test_different_keys_independent(self):
        limiter = RateLimiter(max_requests=2, window_seconds=60)
        assert limiter.check("key-a").allowed is True
        assert limiter.check("key-a").allowed is True
        assert limiter.check("key-a").allowed is False
        assert limiter.check("key-b").allowed is True

    def test_window_expiry(self):
        limiter = RateLimiter(max_requests=1, window_seconds=0)
        assert limiter.check("test-exp").allowed is True
        # window expired, so new slot
        assert limiter.check("test-exp").allowed is True
