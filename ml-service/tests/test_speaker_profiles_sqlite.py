import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import (
    SpeakerProfile,
    SpeakerVerificationError,
)

MODEL_SHA = "d71b85d9b48058ef68004f04f1b78acebefb9dfcf542e19b976a12a5ad1f10b0"


def make_profile(
    speaker_id: str = "speaker-1",
    enrollment_utterances: int = 5,
) -> SpeakerProfile:
    embedding = np.ones(192, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)

    return SpeakerProfile(
        speaker_id=speaker_id,
        embedding=embedding,
        enrollment_utterances=enrollment_utterances,
    )


def test_profile_persists_and_reopens(tmp_path: Path):
    db = tmp_path / "profiles.sqlite3"

    store = SpeakerProfileStore(db)
    saved = store.save(
        make_profile(),
        model_sha256=MODEL_SHA,
    )

    reopened = SpeakerProfileStore(db)
    loaded = reopened.get(
        "speaker-1",
        expected_model_sha256=MODEL_SHA,
    )

    assert loaded is not None
    assert loaded.speaker_id == saved.speaker_id
    assert loaded.enrollment_utterances == 5
    assert loaded.model_sha256 == MODEL_SHA
    assert np.allclose(loaded.embedding, saved.embedding)
    assert reopened.count() == 1


def test_model_mismatch_is_rejected(tmp_path: Path):
    store = SpeakerProfileStore(tmp_path / "profiles.sqlite3")

    store.save(
        make_profile(),
        model_sha256=MODEL_SHA,
    )

    with pytest.raises(
        SpeakerVerificationError,
        match="does not match",
    ):
        store.get(
            "speaker-1",
            expected_model_sha256="0" * 64,
        )


def test_upsert_updates_profile(tmp_path: Path):
    store = SpeakerProfileStore(tmp_path / "profiles.sqlite3")

    store.save(
        make_profile(enrollment_utterances=3),
        model_sha256=MODEL_SHA,
    )

    store.save(
        make_profile(enrollment_utterances=8),
        model_sha256=MODEL_SHA,
    )

    loaded = store.get("speaker-1")

    assert loaded is not None
    assert loaded.enrollment_utterances == 8
    assert store.count() == 1


def test_profiles_are_isolated_by_account_id(tmp_path: Path):
    store = SpeakerProfileStore(tmp_path / "profiles.sqlite3")

    store.save(make_profile(enrollment_utterances=3), model_sha256=MODEL_SHA, account_id="account-a")
    store.save(make_profile(enrollment_utterances=8), model_sha256=MODEL_SHA, account_id="account-b")

    account_a = store.get("speaker-1", account_id="account-a")
    account_b = store.get("speaker-1", account_id="account-b")

    assert account_a is not None
    assert account_b is not None
    assert account_a.enrollment_utterances == 3
    assert account_b.enrollment_utterances == 8
    assert store.get("speaker-1", account_id="account-c") is None


def test_legacy_profiles_migrate_as_unowned_without_account_access(tmp_path: Path):
    db = tmp_path / "profiles.sqlite3"
    profile = make_profile()
    with sqlite3.connect(db) as connection:
        connection.execute(
            """
            CREATE TABLE speaker_profiles (
                speaker_id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                enrollment_utterances INTEGER NOT NULL,
                model_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO speaker_profiles VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile.speaker_id,
                profile.embedding.tobytes(),
                192,
                profile.enrollment_utterances,
                MODEL_SHA,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )

    store = SpeakerProfileStore(db)

    legacy = store.get("speaker-1")
    assert legacy is not None
    assert legacy.account_id is None
    assert store.get("speaker-1", account_id="account-a") is None
    with sqlite3.connect(db) as connection:
        columns = connection.execute("PRAGMA table_info(speaker_profiles)").fetchall()
    assert {column[1] for column in columns} >= {"account_id", "speaker_id"}


def test_delete_profile(tmp_path: Path):
    store = SpeakerProfileStore(tmp_path / "profiles.sqlite3")

    store.save(make_profile(), model_sha256=MODEL_SHA, account_id="account-a")
    store.save(make_profile(), model_sha256=MODEL_SHA, account_id="account-b")
    store.save(make_profile(), model_sha256=MODEL_SHA)

    assert store.delete("speaker-1", account_id="account-a") is True
    assert store.get("speaker-1", account_id="account-a") is None
    assert store.get("speaker-1", account_id="account-b") is not None
    assert store.get("speaker-1") is not None
    assert store.delete("speaker-1", account_id="account-a") is False
    assert store.count() == 2


def test_invalid_embedding_rejected(tmp_path: Path):
    store = SpeakerProfileStore(tmp_path / "profiles.sqlite3")

    bad = SpeakerProfile(
        speaker_id="speaker-1",
        embedding=np.zeros(192, dtype=np.float32),
        enrollment_utterances=1,
    )

    with pytest.raises(
        SpeakerVerificationError,
        match="zero-norm",
    ):
        store.save(
            bad,
            model_sha256=MODEL_SHA,
        )


def test_profile_database_contains_no_audio_columns(tmp_path: Path):
    db = tmp_path / "profiles.sqlite3"
    store = SpeakerProfileStore(db)

    store.save(
        make_profile(),
        model_sha256=MODEL_SHA,
    )

    with sqlite3.connect(db) as connection:
        columns = connection.execute(
            "PRAGMA table_info(speaker_profiles)"
        ).fetchall()

    names = {row[1] for row in columns}

    assert "audio" not in names
    assert "transcript" not in names
    assert "path" not in names
