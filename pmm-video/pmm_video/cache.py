"""A private local index. Units survive interruption; snapshots publish atomically."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .config import PMMError


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def stamp(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def verify(path, expected=None):
    # A changed file can still reuse expensive inference if its bytes match.
    before = stamp(path)
    with path.open("rb") as f:
        version = hashlib.file_digest(f, "sha256").hexdigest()
    if (expected is not None and version != expected) or before != stamp(path):
        raise ValueError("Video changed. Check the source and reload it.")
    return version


def _safe(directory):
    for path in [
        directory,
        *(
            directory / n
            for n in (
                "cache.sqlite3",
                "cache.sqlite3-journal",
                "cache.sqlite3-wal",
                "cache.sqlite3-shm",
                "build.lock",
            )
        ),
    ]:
        if path.is_symlink():
            raise ValueError("Refusing a linked cache entry.")


@contextmanager
def index(root, *, preview=False):
    try:
        with _database(root, preview=preview) as cache:
            yield cache
    except sqlite3.Error:
        raise PMMError(
            "cache", "Cannot read or update the local cache. Check its integrity and locks."
        ) from None


@contextmanager
def _database(root, *, preview):
    directory = Path(root) / "pmm-v2"
    _safe(directory)
    path = directory / "cache.sqlite3"
    if preview:
        if not path.is_file():
            yield Cache(None, True)
        else:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                yield Cache(db, True)
        return
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with FileLock(str(directory / "build.lock")):
        _safe(directory)
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS assets(
                  stamp TEXT PRIMARY KEY, version TEXT NOT NULL, sid TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS units(
                  scope TEXT, k TEXT, uid TEXT, value TEXT, PRIMARY KEY(scope,k));
                CREATE TABLE IF NOT EXISTS snapshots(
                  identity TEXT PRIMARY KEY, revision TEXT, body TEXT);
                CREATE TABLE IF NOT EXISTS refs(
                  identity TEXT, uid TEXT, PRIMARY KEY(identity,uid));
                CREATE TABLE IF NOT EXISTS pending_scopes(
                  inputs TEXT PRIMARY KEY, scope TEXT UNIQUE NOT NULL);
                CREATE TABLE IF NOT EXISTS builds(
                  scope TEXT PRIMARY KEY, status TEXT, planned INTEGER, completed INTEGER,
                  attempts INTEGER, pending INTEGER);
            """)
            yield Cache(db, False)


class Cache:
    def __init__(self, db, preview):
        self.db = db
        self.preview = preview
        self.scope = ""
        self.damaged = set()

    def one(self, sql, args):
        return self.db.execute(sql, args).fetchone() if self.db is not None else None

    def asset(self, path):
        state = stamp(path)
        key = encode(state)
        saved = self.one("SELECT version,sid FROM assets WHERE stamp=?", (key,))
        if saved:
            return (*saved, state)
        if self.preview and self.db is None:
            return uuid4().hex, "v" + uuid4().hex[:16], state
        version = verify(path)
        if stamp(path) != state:
            raise ValueError("Source changed during indexing.")
        # Preserve a renamed inode, distinguish separate copies of identical media.
        old = self.one(
            "SELECT sid FROM assets WHERE stamp LIKE ? AND version=?",
            (f"[{state[0]},{state[1]},%", version),
        )
        sid = old[0] if old else "v" + uuid4().hex[:16]
        if not self.preview:
            with self.db:
                self.db.execute("INSERT INTO assets VALUES(?,?,?)", (key, version, sid))
        return version, sid, state

    def begin(self, identity, rebuild, subtitles):
        # Store the exact input descriptor once, not in every unit's index.
        # Lookup also works when a prior subtitle variant is restored later.
        descriptor = encode([identity, rebuild, subtitles])
        existing = None
        if self.one("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_scopes'", ()):
            existing = self.one("SELECT scope FROM pending_scopes WHERE inputs=?", (descriptor,))
        self.scope = existing[0] if existing else "staged/" + uuid4().hex
        self.rebuild = rebuild
        # An independently rebuilt collection can replace the default for a
        # key, but must not silently change another published snapshot.
        self.retained = {}
        if self.db is not None and not rebuild:
            self.retained = {
                key: scope
                for key, scope in self.db.execute(
                    """SELECT u.k,u.scope FROM refs AS r JOIN units AS u
                ON u.scope='retained/'||r.uid WHERE r.identity=?""",
                    (identity,),
                )
            }
        if not self.preview:
            with self.db:
                if existing is None:
                    self.db.execute(
                        "INSERT INTO pending_scopes VALUES(?,?)", (descriptor, self.scope)
                    )
                self.db.execute(
                    """INSERT INTO builds VALUES(?, 'running',0,0,1,0)
                    ON CONFLICT(scope) DO UPDATE SET attempts=attempts+1,
                    status='running',planned=0,completed=0,pending=0""",
                    (self.scope,),
                )

    def get(self, key, *, allow_empty=False):
        scopes = [self.scope]
        if not self.rebuild:
            if key in self.retained:
                scopes.append(self.retained[key])
            scopes.append("")
        for scope in scopes:
            row = self.one("SELECT uid,value FROM units WHERE scope=? AND k=?", (scope, key))
            if row:
                try:
                    item = json.loads(row[1])
                    if (
                        item["uid"] == row[0]
                        and isinstance(item["text"], str)
                        and (allow_empty or item["text"].strip())
                        and item["key"] == key
                    ):
                        return item
                except (KeyError, ValueError, TypeError):
                    pass
                # The planner may visit an ASR or shared source unit twice.
                # Count distinct unusable entries, never record their content.
                self.damaged.add(row[0])
        return None

    def schedule(self, n):
        if not self.preview:
            with self.db:
                self.db.execute(
                    "UPDATE builds SET planned=planned+?,pending=pending+? WHERE scope=?",
                    (n, n, self.scope),
                )

    def put(self, key, text, *, local=False):
        if not isinstance(text, str):
            raise TypeError("Expected a text result.")
        uid = uuid4().hex
        item = {"uid": uid, "text": text, "key": key}
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO units VALUES(?,?,?,?)", (self.scope, key, uid, encode(item))
            )
            if not local:
                self.db.execute(
                    "UPDATE builds SET completed=completed+1,pending=pending-1 WHERE scope=?",
                    (self.scope,),
                )
        return item

    def fail(self):
        with self.db:
            self.db.execute("UPDATE builds SET status='failed' WHERE scope=?", (self.scope,))

    def publish(self, identity, body, uids):
        revision = uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO snapshots VALUES(?,?,?)", (identity, revision, encode(body))
            )
            self.db.execute("DELETE FROM refs WHERE identity=?", (identity,))
            self.db.executemany(
                "INSERT OR IGNORE INTO refs VALUES(?,?)", ((identity, uid) for uid in uids)
            )
            # Preserve the exact prior version when a different collection
            # still references it. Only publish units used by this revision.
            self.db.execute(
                """UPDATE units SET scope='retained/'||uid
                WHERE scope='' AND uid IN (SELECT uid FROM refs)
                AND k IN (SELECT k FROM units WHERE scope=?
                          AND uid IN (SELECT uid FROM refs WHERE identity=?))""",
                (self.scope, identity),
            )
            self.db.execute(
                """INSERT OR REPLACE INTO units SELECT '', k,uid,value FROM units
                WHERE scope=? AND uid IN (SELECT uid FROM refs WHERE identity=?)""",
                (self.scope, identity),
            )
            self.db.execute("""DELETE FROM units WHERE scope LIKE 'retained/%'
                            AND uid NOT IN (SELECT uid FROM refs)""")
            self.db.execute("DELETE FROM units WHERE scope=?", (self.scope,))
            self.db.execute("DELETE FROM pending_scopes WHERE scope=?", (self.scope,))
            completed = ("rebuild/" if self.rebuild else "load/") + identity
            self.db.execute(
                "UPDATE OR REPLACE builds SET scope=?,status='complete',pending=0 WHERE scope=?",
                (completed, self.scope),
            )
        return revision

    def delete(self, identity, revision):
        with self.db:
            deleted = self.db.execute(
                "DELETE FROM snapshots WHERE identity=? AND revision=?", (identity, revision)
            )
            if not deleted.rowcount:
                raise ValueError("This snapshot is not the current local version.")
            self.db.execute(
                """DELETE FROM units WHERE (scope='' OR scope LIKE 'retained/%') AND uid IN
                (SELECT uid FROM refs WHERE identity=?) AND uid NOT IN
                (SELECT uid FROM refs WHERE identity!=?)""",
                (identity, identity),
            )
            self.db.execute("DELETE FROM refs WHERE identity=?", (identity,))
            # If the deleted snapshot owned the default version for a shared
            # key, make one surviving version available for future collections.
            self.db.execute("UPDATE OR IGNORE units SET scope='' WHERE scope LIKE 'retained/%'")
            self.db.execute(
                "DELETE FROM builds WHERE scope IN (?,?) AND status='complete'",
                ("load/" + identity, "rebuild/" + identity),
            )
