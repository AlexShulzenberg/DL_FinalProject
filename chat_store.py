"""Persistent, single-user chat history for the local Streamlit app."""
import json
import re
import sqlite3
from contextlib import contextmanager

from app import rag
from app.config import APP_DIR

DB = APP_DIR / ".local_chats" / "history.sqlite3"


@contextmanager
def connection():
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db
    finally:
        db.close()


def initialize():
    with connection() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
                slug TEXT UNIQUE NOT NULL, updated TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL, body TEXT NOT NULL, evidence TEXT NOT NULL,
                kind TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS by_chat ON messages(chat,id);
        """)
        db.execute("""INSERT OR IGNORE INTO chats(title,slug)
                      SELECT 'New chat','new chat' WHERE NOT EXISTS (SELECT 1 FROM chats)""")


def chats():
    with connection() as db:
        return db.execute("""SELECT c.*, count(m.id) AS total FROM chats c
                             LEFT JOIN messages m ON m.chat=c.id GROUP BY c.id
                             ORDER BY c.updated DESC,c.id DESC""").fetchall()


def save_title(title, chat=None):
    title = " ".join(title.split())
    if not title or len(title) > 60 or re.search(r'["@#]', title):
        raise ValueError('Use 1-60 characters without @, # or double quotes.')
    try:
        with connection() as db:
            if chat is None:
                return db.execute("INSERT INTO chats(title,slug) VALUES(?,?)",
                                  (title, title.casefold())).lastrowid
            db.execute("UPDATE chats SET title=?,slug=?,updated=CURRENT_TIMESTAMP WHERE id=?",
                       (title, title.casefold(), chat))
            return chat
    except sqlite3.IntegrityError:
        raise ValueError("This chat name is already in use.") from None


def messages(chat):
    with connection() as db:
        return db.execute("SELECT * FROM messages WHERE chat=? ORDER BY id", (chat,)).fetchall()


def add(chat, role, body, hits=(), kind="document"):
    with connection() as db:
        row = db.execute("INSERT INTO messages(chat,role,body,evidence,kind) VALUES(?,?,?,?,?)",
                         (chat, role, body, json.dumps(hits, ensure_ascii=False), kind))
        db.execute("UPDATE chats SET updated=CURRENT_TIMESTAMP WHERE id=?", (chat,))
        return row.lastrowid


def remove(chat, message=None):
    with connection() as db:
        if message is None:
            db.execute("DELETE FROM chats WHERE id=?", (chat,))
        else:
            db.execute("DELETE FROM messages WHERE chat=? AND id=?", (chat, message))


def tag(title):
    return f'@"{title}"' if " " in title else "@" + title


def route(text):
    text = text.strip()
    if not text:
        raise ValueError("Enter a question.")
    if not re.search(r"(?<!\S)[@#]", text):
        return None, text
    match = re.fullmatch(r'[@#](?:"([^"]+)"|([^\s"]+))\s+(.+)', text, re.S)
    if not match or re.search(r"(?<!\S)[@#]", match[3]):
        raise ValueError('Start with one tag, e.g. @"Machine Age" What did we discuss?')
    name = (match[1] or match[2]).casefold()
    target = next((row for row in chats() if row["slug"] == name), None)
    if target is None:
        raise ValueError("Chat not found. Copy its tag from History.")
    return target, match[3].strip()


def overlap_for(size):
    return round(size * 25 / 120)


def chat_chunks(target, size, overlap):
    chunks = []
    for msg in messages(target["id"]):
        if msg["kind"] in ("error", "results", "invalid"):
            continue
        source = f'{tag(target["title"])} · {msg["role"]} · message {msg["id"]}'
        chunks.extend(rag.split_docs({source: [msg["body"]]}, size, overlap))
    return chunks


def respond(chat, prompt, selected_docs, k, weight, size, minimum, search_only):
    # Exclude the current question from a search of its own chat.
    try:
        target, question = route(prompt)
    except ValueError as exc:
        add(chat, "user", prompt, kind="invalid")
        add(chat, "assistant", str(exc), kind="error")
        return
    previous = [] if target else messages(chat)
    kind = "tag" if target else "document"
    overlap = overlap_for(size)
    chunks = (chat_chunks(target, size, overlap) if target else
              rag.split_docs(selected_docs, size, overlap))
    add(chat, "user", prompt, kind=kind)
    if not chunks:
        add(chat, "assistant", "This chat has no searchable messages." if target else
            "Select a document or use a chat tag.", kind="error")
        return
    if rag.injection(question):
        add(chat, "assistant", rag.REFUSAL, kind="error")
        return

    # Previous document questions clarify follow-ups but never serve as evidence.
    followup = re.match(r"^(and|what about|how about|it|they|а|и|он[аи]?|что насч[её]т)\b",
                        question, re.I)
    if not target and followup:
        for msg in reversed(previous):
            if msg["role"] == "user" and msg["kind"] == "document":
                if not rag.injection(msg["body"]):
                    question = f'Previous question: {msg["body"]}\nFollow-up: {question}'
                break
    try:
        hits = rag.retrieve(question, rag.build_index(chunks), k, weight, search_only)
        hits = [h for h in hits if h[1] >= minimum]
    except Exception as exc:
        add(chat, "assistant", f"Search failed: {exc}", kind="error")
        return

    # Store only references to other chats, so deletion also hides their previews.
    evidence = [([c.source, 1, c.number, "", size] if target else c, score, dense, lex)
                for c, score, dense, lex in hits]
    if not hits:
        add(chat, "assistant", "No matches in this chat." if target else rag.REFUSAL, kind="error")
    elif search_only:
        add(chat, "assistant", f"Found {len(hits)} passages.", evidence, "results")
    else:
        try:
            result = rag.answer(question, hits)
            if result == rag.CITATION_ERROR:
                add(chat, "assistant", result, evidence, "error")
            elif result == rag.REFUSAL:
                add(chat, "assistant", "No supporting message in this chat." if target
                    else result, evidence, "error")
            else:
                add(chat, "assistant", result, evidence, kind)
        except Exception as exc:
            add(chat, "assistant", f"Qwen unavailable ({type(exc).__name__}). "
                "Check the download or use Search only.", evidence, "error")


def preview(chunk):
    source, _, number, text, *metadata = chunk
    if text:
        return text
    match = re.search(r"message (\d+)$", source)
    if not match:
        return "Message unavailable."
    with connection() as db:
        row = db.execute("SELECT body FROM messages WHERE id=?", (int(match[1]),)).fetchone()
    if not row:
        return "Message deleted."
    size = metadata[0] if metadata else chunk[1]
    start = (number - 1) * (size - overlap_for(size))
    return " ".join(row["body"].split()[start:start+size])

def grouped_sources(message, hits, compact=False):
    cited, other = [], []
    for hit in hits:
        chunk, score, _, _ = hit
        source, page, number, snippet = chunk[:4]
        location = f", p. {page}" if snippet else ""
        ref = f"[{source}{location}, #{number}]"
        if ref in message:
            cited.append(hit)
            label = f"[{len(cited)}] {source}{location} | score {score:.3f}"
            message = message.replace(ref, f"[{len(cited)}]" if compact else label)
        else:
            other.append(hit)
    return message, cited, other
