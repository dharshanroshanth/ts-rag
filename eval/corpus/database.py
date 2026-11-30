"""Database pool configuration and transactional click counter helpers."""

DEFAULT_POOL_SIZE = 10
STATEMENT_TIMEOUT_MS = 5000
IDLE_TIMEOUT_MS = 30000


def build_dsn(host: str, port: int, db_name: str, sslmode: str = "verify-full") -> str:
    """Build a PostgreSQL DSN with explicit statement_timeout and verified TLS."""
    return (
        f"postgresql://{host}:{port}/{db_name}"
        f"?sslmode={sslmode}&options=-c%20statement_timeout%3D{STATEMENT_TIMEOUT_MS}"
    )
