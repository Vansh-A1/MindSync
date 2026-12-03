"""Authenticated encryption of new mentor payloads. The legacy vitals DB is separate."""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken


class MentorStorageError(RuntimeError):
    pass


class MentorStore:
    def __init__(self, path, key_path=None, key=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        key_path = Path(key_path or self.path.with_suffix('.key'))
        if key is None:
            if key_path.exists():
                key = key_path.read_bytes().strip()
            else:
                if self.path.exists() and self.path.stat().st_size:
                    raise MentorStorageError('Mentor encryption key missing; restore it, do not reset the database')
                key = Fernet.generate_key()
                fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'wb') as out:
                    out.write(key)
            key_path.chmod(0o600)
        self.cipher = Fernet(key.encode() if isinstance(key, str) else key)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        os.close(fd)
        self.path.chmod(0o600)
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS mentor_records (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, profile_id TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL,
                unique_key TEXT UNIQUE, payload BLOB NOT NULL)''')
            db.execute('CREATE INDEX IF NOT EXISTS mentor_profile_kind ON mentor_records(profile_id,kind,created_at)')
        # Validate the key immediately, without exposing private plaintext.
        with self.connect() as db:
            row = db.execute('SELECT payload FROM mentor_records LIMIT 1').fetchone()
        if row:
            self.decode(row['payload'])

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA secure_delete=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def encode(self, value):
        return self.cipher.encrypt(json.dumps(value, ensure_ascii=False).encode())

    def decode(self, value, profile=None, kind=None):
        try:
            envelope = json.loads(self.cipher.decrypt(value))
            if profile is not None and (envelope.get('profile') != profile or envelope.get('kind') != kind):
                raise MentorStorageError('Encrypted mentor record does not match its profile')
            return envelope['data']
        except (InvalidToken, ValueError, TypeError, KeyError, AttributeError):
            raise MentorStorageError('Mentor data cannot be decrypted with the configured key') from None

    def put(self, kind, profile, payload, now, *, record_id=None, status='saved', unique_key=None):
        record_id = record_id or uuid.uuid4().hex
        stamp = now.isoformat()
        with self.connect() as db:
            if unique_key:
                old = db.execute('SELECT id FROM mentor_records WHERE unique_key=?', (unique_key,)).fetchone()
                if old:
                    return old['id']
            db.execute('''INSERT INTO mentor_records VALUES (?,?,?,?,?,?,?,?)
              ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at,
              status=excluded.status WHERE mentor_records.profile_id=excluded.profile_id AND mentor_records.kind=excluded.kind''',
              (record_id, kind, profile, stamp, stamp, status, unique_key, self.encode({'profile':profile,'kind':kind,'data':payload})))
        return record_id

    def list(self, profile, kind, *, limit=250):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM mentor_records WHERE profile_id=? AND kind=? ORDER BY created_at DESC,id DESC LIMIT ?',
                              (profile, kind, min(limit, 2000))).fetchall()
        return [{**{k: row[k] for k in ['id', 'created_at', 'updated_at', 'status']}, **self.decode(row['payload'],profile,kind)} for row in rows]

    def get(self, profile, kind, record_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM mentor_records WHERE profile_id=? AND kind=? AND id=?', (profile, kind, record_id)).fetchone()
        if not row:
            return None
        return {**{k: row[k] for k in ['id', 'created_at', 'updated_at', 'status']}, **self.decode(row['payload'],profile,kind)}

    def delete(self, profile, kind, record_id=None):
        with self.connect() as db:
            if record_id:
                return db.execute('DELETE FROM mentor_records WHERE profile_id=? AND kind=? AND id=?', (profile, kind, record_id)).rowcount
            return db.execute('DELETE FROM mentor_records WHERE profile_id=? AND kind=?', (profile, kind)).rowcount

    def prune(self, profile, kind, before):
        with self.connect() as db:
            db.execute('DELETE FROM mentor_records WHERE profile_id=? AND kind=? AND created_at<?', (profile, kind, before.isoformat()))


def opaque_token():
    return secrets.token_urlsafe(32)
