from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_query


MEMORY_COLLECTION = "semantic_memory"


# ============================================================
# Qdrant Client
# ============================================================

client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


# ============================================================
# Create Memory Collection
# ============================================================

def initialize_memory_collection():
    """
    Creates the semantic memory collection if needed
    and ensures the user_id payload index exists.
    """

    collections = client.get_collections()

    exists = any(
        collection.name == MEMORY_COLLECTION
        for collection in collections.collections
    )

    if not exists:

        client.create_collection(
            collection_name=MEMORY_COLLECTION,
            vectors_config=models.VectorParams(
                size=1536,
                distance=models.Distance.COSINE,
            ),
        )

        print(
            "✅ Semantic memory collection created."
        )

    else:

        print(
            "✅ Semantic memory collection already exists."
        )

    # --------------------------------------------------------
    # Required for user_id filtering
    # --------------------------------------------------------

    try:

        client.create_payload_index(
            collection_name=MEMORY_COLLECTION,
            field_name="user_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

        print(
            "✅ Semantic memory user_id index ready."
        )

    except Exception as e:

        # Index may already exist
        print(
            f"ℹ️ Semantic memory user_id index: {e}"
        )


# ============================================================
# Store Memory
# ============================================================

def store_memory(
    memory: str,
    user_id: str,
    memory_type: str = "general",
):
    """
    Stores a long-term semantic memory in Qdrant.
    """

    if not memory.strip():
        return

    vector = embed_query(memory)

    point = models.PointStruct(
        id=str(uuid4()),

        vector=vector,

        payload={
            "memory": memory,
            "user_id": user_id,
            "memory_type": memory_type,
        },
    )

    client.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[point],
    )


# ============================================================
# Retrieve Memories
# ============================================================

def retrieve_memories(
    query: str,
    user_id: str,
    limit: int = 3,
):
    """
    Retrieves memories relevant to the current query.
    """

    try:

        query_vector = embed_query(query)

        response = client.query_points(
            collection_name=MEMORY_COLLECTION,

            query=query_vector,

            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(
                            value=user_id
                        ),
                    )
                ]
            ),

            limit=limit,

            with_payload=True,
        )

        memories = []

        for result in response.points:

            payload = result.payload or {}

            memory = payload.get(
                "memory"
            )

            if memory:
                memories.append(memory)

        return memories

    except Exception as e:

        print(
            f"⚠️ Memory retrieval failed: {e}"
        )

        return []


def memory_exists(
    memory: str,
    user_id: str,
    threshold: float = 0.75,
) -> bool:

    try:

        vector = embed_query(memory)

        response = client.query_points(
            collection_name=MEMORY_COLLECTION,

            query=vector,

            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(
                            value=user_id
                        ),
                    )
                ]
            ),

            limit=1,
            with_payload=True,
        )

        if not response.points:
            return False

        score = response.points[0].score

        print(
            f"🧠 Memory similarity: {score:.4f}"
        )

        return score >= threshold

    except Exception as e:

        print(
            f"⚠️ Memory duplicate check failed: {e}"
        )

        return False