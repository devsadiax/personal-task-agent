"""
The agent's toolbox.
"""

import os
import datetime
from groq import Groq
from dotenv import load_dotenv
import config

load_dotenv()

_client = Groq()

# ---------------------------------------------------------------------------
# TOOL 1 — research
# ---------------------------------------------------------------------------
research_schema = {
    "type": "function",
    "function": {
        "name": "research",
        "description": (
            "Research a topic and return a short, factual set of notes about it. "
            "Use this when you need information before writing anything."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "The subject to research, e.g. 'the James Webb telescope'.",
                }
            },
            "required": ["topic"],
        },
    },
}

def research(topic: str) -> str:
    prompt = (
        f"Write concise, factual research notes about: {topic}.\n"
        "Use short paragraphs or bullets. No preamble, just the notes."
    )
    resp = _client.chat.completions.create(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

# ---------------------------------------------------------------------------
# TOOL 2 — save_note
# ---------------------------------------------------------------------------
save_note_schema = {
    "type": "function",
    "function": {
        "name": "save_note",
        "description": (
            "Save text to a note file so it can be reused later. "
            "Use this to store research findings before writing a summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "File name only, e.g. 'webb-notes.md'. No folders.",
                },
                "content": {
                    "type": "string",
                    "description": "The text to save.",
                },
            },
            "required": ["filename", "content"],
        },
    },
}

def save_note(filename: str, content: str) -> str:
    os.makedirs(config.NOTES_DIR, exist_ok=True)
    safe_name = os.path.basename(filename)
    path = os.path.join(config.NOTES_DIR, safe_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved {len(content)} characters to {path}"

# ---------------------------------------------------------------------------
# TOOL 3 — send_email
# ---------------------------------------------------------------------------
send_email_schema = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": (
            "Send an email summary to a recipient. "
            "Use this as the final step once the notes are ready."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "The full email body."},
            },
            "required": ["to", "subject", "body"],
        },
    },
}

def send_email(to: str, subject: str, body: str) -> str:
    when = datetime.datetime.now().strftime("%H:%M:%S")
    print("\n----- DRY-RUN EMAIL -------------------------------")
    print(f"time: {when}")
    print(f"to: {to}")
    print(f"subject: {subject}")
    print("body:")
    print(body)
    print("---------------------------------------------------\n")
    return f"(dry-run) email to {to} prepared but not actually sent"

# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [research_schema, save_note_schema, send_email_schema]
TOOL_FUNCTIONS = {
    "research": research,
    "save_note": save_note,
    "send_email": send_email,
}