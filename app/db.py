"""
Database access for archive records (PostgreSQL in production).

Records keep their existing dictionary shape and are stored as a JSON document
per row, with a few columns pulled out for sorting and filtering. That lets the
services keep working with plain dicts while the storage becomes transactional.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping
from typing import Any, Generic, Optional, TypeVar

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Engine,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB

from app.config import settings

JSONDocument = JSON().with_variant(JSONB(), "postgresql")

metadata = MetaData()

transcriptions_table = Table(
    "transcriptions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("filename", String(512), nullable=False, default=""),
    Column("created_at", String(40), nullable=False, index=True),
    Column("is_video", Boolean, nullable=False, default=False),
    Column("model_used", String(128), nullable=False, default=""),
    Column("data", JSONDocument, nullable=False),
)

tts_results_table = Table(
    "tts_results",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("created_at", String(40), nullable=False, index=True),
    Column("model", String(128), nullable=False, default=""),
    Column("data", JSONDocument, nullable=False),
)

_engine: Optional[Engine] = None


def get_engine() -> Engine:
    """Return the shared engine, creating it from settings on first use."""
    global _engine
    if _engine is None:
        url = settings.DATABASE_URL
        connect_args: dict[str, Any] = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    return _engine


def reset_engine() -> None:
    """Dispose the engine so the next call re-reads settings (used by tests)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
    _engine = None


def init_db() -> None:
    """Create tables that do not exist yet."""
    metadata.create_all(get_engine())


def check_db() -> bool:
    """Return True when the database answers a trivial query."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


V = TypeVar("V")


class RecordStore(MutableMapping[str, V], Generic[V]):
    """
    Dict-like access to one table of JSON records.

    Reads return fresh copies. After changing a record, assign it back
    (``store[record_id] = record``) to save it.
    """

    def __init__(
        self,
        table: Table,
        encode: Callable[[V], dict[str, Any]],
        decode: Callable[[dict[str, Any]], V],
        columns: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self.table = table
        self._encode = encode
        self._decode = decode
        self._columns = columns

    def __getitem__(self, key: str) -> V:
        with get_engine().connect() as conn:
            row = conn.execute(
                select(self.table.c.data).where(self.table.c.id == key)
            ).first()
        if row is None:
            raise KeyError(key)
        return self._decode(dict(row.data))

    def __setitem__(self, key: str, value: V) -> None:
        document = self._encode(value)
        document["id"] = key
        values = {**self._columns(document), "data": document}
        with get_engine().begin() as conn:
            result = conn.execute(
                update(self.table).where(self.table.c.id == key).values(**values)
            )
            if result.rowcount == 0:
                conn.execute(insert(self.table).values(id=key, **values))

    def __delitem__(self, key: str) -> None:
        with get_engine().begin() as conn:
            result = conn.execute(delete(self.table).where(self.table.c.id == key))
        if result.rowcount == 0:
            raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with get_engine().connect() as conn:
            row = conn.execute(
                select(self.table.c.id).where(self.table.c.id == key)
            ).first()
        return row is not None

    def __iter__(self) -> Iterator[str]:
        with get_engine().connect() as conn:
            ids = conn.execute(
                select(self.table.c.id).order_by(self.table.c.created_at.desc())
            ).scalars()
            return iter(list(ids))

    def __len__(self) -> int:
        with get_engine().connect() as conn:
            return int(
                conn.execute(select(func.count()).select_from(self.table)).scalar_one()
            )

    def all(self) -> list[V]:
        """Return every record, newest first, in a single query."""
        with get_engine().connect() as conn:
            rows = conn.execute(
                select(self.table.c.data).order_by(self.table.c.created_at.desc())
            ).all()
        return [self._decode(dict(row.data)) for row in rows]

    def clear(self) -> None:
        with get_engine().begin() as conn:
            conn.execute(delete(self.table))
