import os
from .connection import close_pool

# Cleanup connection pool on exit
import atexit
atexit.register(close_pool)
