"""Database connection pool and transaction helper."""

DEFAULT_POOL_SIZE = 10
STATEMENT_TIMEOUT_MS = 5000


def build_dsn(host: str, port: int, db_name: str) -> str:
    """Build a PostgreSQL connection string with explicit statement timeout."""
    return f"postgresql://{host}:{port}/{db_name}?options=-c%20statement_timeout%3D{STATEMENT_TIMEOUT_MS}"
