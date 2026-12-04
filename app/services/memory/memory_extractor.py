import json
from langchain_openai import ChatOpenAI


memory_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)


def extract_memory(
    query: str,
    answer: str,
    existing_memories: list[str] | None = None,
):
    """
    Extracts only genuinely new, durable user information.
    """

    existing_memories = existing_memories or []

    existing_text = "\n".join(
        f"- {memory}"
        for memory in existing_memories
    )

    prompt = f"""
You are a long-term memory extractor.

Determine whether the conversation contains NEW,
durable information about the user that should be
remembered.

Existing memories:
{existing_text}

Important rules:

- Do NOT create a memory if the information is already
  present in the existing memories.
- Do NOT create a memory merely because the user asked
  a question about an existing memory.
- Do NOT duplicate an existing memory using different wording.
- Only create a memory when the conversation provides
  genuinely new information.

Good memories:
- user preferences
- recurring interests
- long-term goals
- project context
- stable instructions

Do NOT remember:
- temporary questions
- ordinary facts
- one-time requests
- sensitive personal information

Return ONLY valid JSON:

{{
    "remember": true or false,
    "memory": "short useful memory",
    "memory_type": "preference | goal | project | interest | general"
}}

User:
{query}

Assistant:
{answer}
"""

    try:

        response = memory_llm.invoke(prompt)

        content = response.content.strip()

        content = (
            content
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )

        return json.loads(content)

    except Exception as e:

        print(
            f"⚠️ Memory extraction failed: {e}"
        )

        return {
            "remember": False,
            "memory": "",
            "memory_type": "general",
        }