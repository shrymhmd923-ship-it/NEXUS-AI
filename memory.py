
import sqlite3
from contextlib import contextmanager

DATABASE_NAME = "nexus_memory.db"


# 1. Connect to database
@contextmanager
def get_connection():

    connection = sqlite3.connect(DATABASE_NAME)

    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# 2. Initialize database
def init_db():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                title TEXT NOT NULL,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                conversation_id INTEGER NOT NULL,

                role TEXT NOT NULL,

                content TEXT NOT NULL,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)

            )
        """)


# 3. Create a new conversation
def create_conversation(title="New Chat"):

    with get_connection() as connection:

        cursor = connection.execute(
            "INSERT INTO conversations (title) VALUES (?)",
            (title,)
        )

        return cursor.lastrowid


# 4. Save a message
def save_message(conversation_id, role, content):

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, role, content)
        )


# 5. Retrieve conversation messages
def get_messages(conversation_id):

    with get_connection() as connection:

        cursor = connection.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        )

        return cursor.fetchall()


# 6. Retrieve all conversations
def get_conversations():

    with get_connection() as connection:

        cursor = connection.execute(
            """
            SELECT id, title, created_at
            FROM conversations
            ORDER BY id DESC
            """
        )

        return cursor.fetchall()


# 7. Update conversation title
def update_conversation_title(conversation_id, title):

    with get_connection() as connection:

        connection.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (title, conversation_id)
        )
