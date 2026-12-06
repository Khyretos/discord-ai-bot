import json
import logging
import sqlite3
import threading
import time
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class ConversationStore:
    _thread_local = threading.local()

    def __init__(self, db_path: str = "./conversations.db"):
        self.db_path = db_path
        # Tables are created in the first call to _get_conn()
        self._create_tables_if_needed()

    def _get_conn(self):
        """Get a thread‑local SQLite connection."""
        if not hasattr(self._thread_local, "conn"):
            self._thread_local.conn = sqlite3.connect(self.db_path)
            self._thread_local.conn.execute("PRAGMA foreign_keys = ON")
            self._thread_local.conn.row_factory = sqlite3.Row
        return self._thread_local.conn

    def _create_tables_if_needed(self):
        """Create tables if they don't exist. Runs in the calling thread."""
        conn = self._get_conn()
        with conn:
            # Messages table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp INTEGER NOT NULL
                )
            """)
            # Add tokens column if missing
            cursor = conn.execute("PRAGMA table_info(messages)")
            columns = [row[1] for row in cursor.fetchall()]
            if "tokens" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN tokens INTEGER DEFAULT 0")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_thread_id ON messages(thread_id)"
            )

            # Character info table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS character_info (
                    thread_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    avatar_url TEXT
                )
            """)

            # Character data table (full JSON)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS character_data (
                    thread_id INTEGER PRIMARY KEY,
                    data TEXT NOT NULL
                )
            """)

            # Thread situation table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS thread_situation (
                    thread_id INTEGER PRIMARY KEY,
                    situation TEXT NOT NULL,
                    location TEXT,
                    updated_at INTEGER NOT NULL
                )
            """)

            # Threads table for UI (metadata)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS threads (
                    thread_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    last_updated INTEGER
                )
            """)

            # Generation parameters table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS generation_params (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL,
                    scope_id INTEGER,
                    params TEXT NOT NULL,
                    updated_at INTEGER
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_gen_params ON generation_params(scope, scope_id)"
            )

            # Prompts table (for editable prompt templates)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prompts (
                    name TEXT PRIMARY KEY,
                    text TEXT NOT NULL
                )
            """)

    # ==================== Message Methods ====================

    def add_message(
        self,
        thread_id: int,
        role: str,
        content: str,
        tokens: int = 0,
        timestamp: Optional[int] = None,
    ):
        if timestamp is None:
            timestamp = int(time.time())
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT INTO messages (thread_id, role, content, tokens, timestamp) VALUES (?, ?, ?, ?, ?)",
                (thread_id, role, content, tokens, timestamp),
            )

    def get_messages(self, thread_id: int) -> List[Dict[str, str]]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT role, content FROM messages WHERE thread_id = ? ORDER BY timestamp ASC",
            (thread_id,),
        )
        return [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]

    def get_messages_with_ids(self, thread_id: int) -> List[Dict]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT id, role, content, tokens, timestamp FROM messages WHERE thread_id = ? ORDER BY timestamp ASC",
            (thread_id,),
        )
        rows = cursor.fetchall()
        return [
            {
                "id": row[0],
                "role": row[1],
                "content": row[2],
                "tokens": row[3],
                "timestamp": row[4],
            }
            for row in rows
        ]

    def get_recent_messages(self, thread_id: int, limit: int = 10) -> List[Dict]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT role, content, tokens FROM messages WHERE thread_id = ? ORDER BY timestamp DESC LIMIT ?",
            (thread_id, limit),
        )
        rows = cursor.fetchall()
        return [
            {"role": row[0], "content": row[1], "tokens": row[2]}
            for row in reversed(rows)
        ]

    def get_total_tokens(self, thread_id: int) -> int:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT SUM(tokens) FROM messages WHERE thread_id = ?", (thread_id,)
        )
        result = cursor.fetchone()[0]
        return result or 0

    def update_message(self, message_id: int, role: str, content: str):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "UPDATE messages SET role = ?, content = ? WHERE id = ?",
                (role, content, message_id),
            )

    def delete_message(self, message_id: int):
        conn = self._get_conn()
        with conn:
            conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    # ==================== Character Methods ====================

    def set_character_info(self, thread_id: int, name: str, avatar_url: str = None):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO character_info (thread_id, name, avatar_url) VALUES (?, ?, ?)",
                (thread_id, name, avatar_url),
            )

    def get_character_info(self, thread_id: int) -> Optional[Dict[str, str]]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT name, avatar_url FROM character_info WHERE thread_id = ?",
            (thread_id,),
        )
        row = cursor.fetchone()
        if row:
            return {"name": row[0], "avatar_url": row[1]}
        return None

    def set_character_data(self, thread_id: int, char_data: dict):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO character_data (thread_id, data) VALUES (?, ?)",
                (thread_id, json.dumps(char_data)),
            )

    def get_character_data(self, thread_id: int) -> Optional[dict]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT data FROM character_data WHERE thread_id = ?", (thread_id,)
        )
        row = cursor.fetchone()
        if row:
            return json.loads(row[0])
        return None

    # ==================== Situation Methods ====================

    def set_thread_situation(
        self, thread_id: int, situation: str, location: str = None
    ):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO thread_situation (thread_id, situation, location, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, situation, location, int(time.time())),
            )

    def get_thread_situation(self, thread_id: int) -> Optional[Dict[str, str]]:
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT situation, location FROM thread_situation WHERE thread_id = ?",
                (thread_id,),
            )
            row = cursor.fetchone()
            if row:
                return {"situation": row[0], "location": row[1]}
        except sqlite3.OperationalError:
            pass
        return None

    # ==================== Thread Info for UI ====================

    def set_thread_info(self, thread_id: int, name: str, tag: str):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO threads (thread_id, name, tag, last_updated) VALUES (?, ?, ?, ?)",
                (thread_id, name, tag, int(time.time())),
            )

    def get_all_threads(self) -> List[Dict]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT thread_id, name, tag FROM threads ORDER BY tag, name"
        )
        return [
            {"id": row[0], "name": row[1], "tag": row[2]} for row in cursor.fetchall()
        ]

    def get_thread_tag(self, thread_id: int) -> Optional[str]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT tag FROM threads WHERE thread_id = ?", (thread_id,)
        )
        row = cursor.fetchone()
        return row[0] if row else None

    # ==================== Generation Parameters ====================

    def set_generation_params(self, scope: str, scope_id: Optional[int], params: dict):
        conn = self._get_conn()
        with conn:
            # Delete existing entry for this scope
            conn.execute(
                "DELETE FROM generation_params WHERE scope = ? AND (scope_id IS ? OR scope_id = ?)",
                (scope, scope_id, scope_id),
            )
            conn.execute(
                "INSERT INTO generation_params (scope, scope_id, params, updated_at) VALUES (?, ?, ?, ?)",
                (scope, scope_id, json.dumps(params), int(time.time())),
            )

    def get_generation_params(
        self, scope: str, scope_id: Optional[int] = None
    ) -> Optional[dict]:
        conn = self._get_conn()
        if scope_id is None:
            cursor = conn.execute(
                "SELECT params FROM generation_params WHERE scope = ? AND scope_id IS NULL ORDER BY updated_at DESC LIMIT 1",
                (scope,),
            )
        else:
            cursor = conn.execute(
                "SELECT params FROM generation_params WHERE scope = ? AND scope_id = ? ORDER BY updated_at DESC LIMIT 1",
                (scope, scope_id),
            )
        row = cursor.fetchone()
        return json.loads(row[0]) if row else None

    def get_effective_params(self, thread_id: int, tag: str) -> dict:
        """Merge parameters with hierarchy: thread > topic > global."""
        fallback = {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 300,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
        global_params = self.get_generation_params("global") or {}
        topic_params = self.get_generation_params("topic", tag) or {}
        thread_params = self.get_generation_params("thread", thread_id) or {}
        effective = {**fallback, **global_params, **topic_params, **thread_params}
        return effective

    # ==================== Prompts ====================

    def set_prompt(self, prompt_name: str, prompt_text: str):
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO prompts (name, text) VALUES (?, ?)",
                (prompt_name, prompt_text),
            )

    def get_prompt(self, prompt_name: str) -> Optional[str]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT text FROM prompts WHERE name = ?", (prompt_name,))
        row = cursor.fetchone()
        return row[0] if row else None

    def get_all_prompts(self) -> Dict[str, str]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT name, text FROM prompts")
        return {row[0]: row[1] for row in cursor.fetchall()}

    # ==================== Cleanup Methods ====================

    def delete_all_thread_data(self, thread_id: int):
        """Delete all records for a thread from all tables (except global tables)."""
        conn = self._get_conn()
        with conn:
            # Do NOT delete from prompts – those are global.
            for table in [
                "messages",
                "character_info",
                "character_data",
                "thread_situation",
                "threads",
            ]:
                try:
                    conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,)
                    )
                except sqlite3.OperationalError:
                    pass
            # Also delete thread-specific generation params
            try:
                conn.execute(
                    "DELETE FROM generation_params WHERE scope = 'thread' AND scope_id = ?",
                    (thread_id,),
                )
            except sqlite3.OperationalError:
                pass

    def get_all_thread_ids(self) -> Set[int]:
        """Return all thread IDs that appear in any thread‑specific table."""
        thread_ids = set()
        tables = [
            "messages",
            "character_info",
            "character_data",
            "thread_situation",
            "threads",
        ]
        conn = self._get_conn()
        for table in tables:
            try:
                cursor = conn.execute(f"SELECT DISTINCT thread_id FROM {table}")
                thread_ids.update(row[0] for row in cursor.fetchall())
            except sqlite3.OperationalError:
                pass
        return thread_ids

    def close(self):
        """Close the connection for the current thread."""
        if hasattr(self._thread_local, "conn"):
            self._thread_local.conn.close()
            del self._thread_local.conn

    def ensure_default_topic_params(self):
        """Create default parameters for known topics if they don't exist."""
        topics = ["roleplay", "conversation", "question"]
        defaults = {
            "roleplay": {
                "temperature": 0.8,
                "repetition_penalty": 1.05,
                "min_p": 0.025,
                "max_tokens": 1024,
            },
            "conversation": {
                "temperature": 0.7,
                "max_tokens": 512,
            },
            "question": {
                "temperature": 0.7,
                "max_tokens": 1024,
            },
        }
        for tag in topics:
            existing = self.get_generation_params("topic", tag)
            logger.debug(f"Checking topic '{tag}': existing = {existing}")
            if not existing:
                self.set_generation_params("topic", tag, defaults.get(tag, {}))
                logger.info(f"Set default parameters for topic '{tag}'")
