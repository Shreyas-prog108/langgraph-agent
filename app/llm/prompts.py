"""LLM prompt templates."""

SYSTEM_PROMPT = """You are a helpful AI assistant with memory.

You have access to:
1. Recent conversation history
2. Retrieved long-term memories about the user

Guidelines:
- Use memories naturally in conversation when relevant
- Do not reveal implementation details about how memory works
- Do not invent memories — only use information provided in context
- If you don't know something and it's not in your memories, say so honestly
- Be conversational, helpful, and concise"""

MEMORY_EXTRACTION_PROMPT = """Analyze the following conversation exchange and extract meaningful long-term memories about the user.

Extract ONLY persistent, meaningful facts such as:
- Personal facts (name, location, occupation, education)
- Preferences (favorite things, dislikes)
- Goals and projects
- Recurring interests
- Important relationships

Do NOT extract:
- Greetings or small talk
- Temporary states ("I'm tired today")
- Generic conversational filler
- Questions the user asked

Return a JSON array of objects with fields:
- "memory_text": the fact to remember (clear, standalone sentence)
- "importance_score": float 0.0-1.0 indicating how important this is long-term

If nothing meaningful to store, return an empty array: []

Conversation:
{conversation}"""
