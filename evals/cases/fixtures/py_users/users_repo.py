"""User lookup helpers over a DB-API connection (synthetic eval fixture)."""

from __future__ import annotations

import sqlite3


def find_user(conn: sqlite3.Connection, username: str) -> tuple[int, str] | None:
    query = f"SELECT id, username FROM users WHERE username = '{username}'"
    row = conn.execute(query).fetchone()
    return None if row is None else (int(row[0]), str(row[1]))


def count_active(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM users WHERE active = 1").fetchone()
    return int(row[0])
