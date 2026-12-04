import json
import os

import redis.asyncio as redis


# ============================================================
# Redis Configuration
# ============================================================

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379"
)

CACHE_TTL = int(
    os.getenv(
        "CACHE_TTL",
        "3600"
    )
)


# ============================================================
# Redis Client
# ============================================================

redis_client = redis.from_url(
    REDIS_URL,
    decode_responses=True
)


# ============================================================
# Cache Key
# ============================================================

def create_cache_key(query: str) -> str:

    normalized_query = " ".join(
        query.lower().strip().split()
    )

    return f"rag:query:{normalized_query}"


# ============================================================
# Get Cached Response
# ============================================================

async def get_cached_response(
    query: str
):

    try:

        key = create_cache_key(query)

        cached = await redis_client.get(key)

        if cached:

            return json.loads(cached)

        return None

    except Exception as e:

        print(
            f"⚠️ Redis GET failed: {e}"
        )

        return None


# ============================================================
# Store Response
# ============================================================

async def cache_response(
    query: str,
    response: dict
):

    try:

        key = create_cache_key(query)

        await redis_client.setex(
            key,
            CACHE_TTL,
            json.dumps(response)
        )

    except Exception as e:

        print(
            f"⚠️ Redis SET failed: {e}"
        )