"""One initial project schema for the desktop and headless MCP server."""
try:
    from .layer_alignment import ensure_alignment_schema
except ImportError:
    from layer_alignment import ensure_alignment_schema


def ensure_trace_schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS trace_candidates (
        id INTEGER PRIMARY KEY, layer TEXT NOT NULL,
        x REAL NOT NULL, y REAL NOT NULL, width REAL NOT NULL, height REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'candidate',
        CHECK(status IN ('candidate','accepted','rejected')))""")


def ensure_project_schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS layers (name TEXT PRIMARY KEY, path TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS markers (id INTEGER PRIMARY KEY, layer TEXT, x REAL, y REAL, label TEXT)")
    ensure_alignment_schema(db)
    ensure_trace_schema(db)
