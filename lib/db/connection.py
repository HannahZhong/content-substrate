import os
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

# Global connection pool
_pool = None

def get_connection_pool():
    global _pool
    if _pool is None:
        # Read from DATABASE_URL, fallback to local dev url
        db_url = os.environ.get("DATABASE_URL")
        if not db_url:
            raise RuntimeError(
                "DATABASE_URL is not set. Copy env.example to .env and configure it."
            )
        
        def configure_connection(conn):
            # Register pgvector adapter on every new connection
            register_vector(conn)
            
        _pool = ConnectionPool(
            conninfo=db_url,
            configure=configure_connection,
            min_size=1,
            max_size=10
        )
    return _pool

def get_connection():
    """Get a connection from the pool. Use with 'with get_connection() as conn:'"""
    return get_connection_pool().connection()

def close_pool():
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
