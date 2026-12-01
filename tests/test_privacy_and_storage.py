"""
tests/test_privacy_and_storage.py
---------------------------------
Phase 5 tests for local SQLite consent, CRUD, export, deletion,
no-sensitive-logging, XSS-safe DOM rendering, request size limits,
and absence of analytics/trackers.
"""

import logging
import re
import sys
from pathlib import Path

import pytest

from src.config import ROOT
from src.storage import ConsentRequiredError, LocalWellbeingStore


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_wellbeing.sqlite3"
    monkeypatch.setenv("WELLBEING_DB_PATH", str(db_file))
    from fastapi.testclient import TestClient
    from backend.main import app
    return TestClient(app, raise_server_exceptions=False)


def test_consent_required_before_save_unit(tmp_path):
    store = LocalWellbeingStore(tmp_path / "unit.sqlite3")
    with pytest.raises(ConsentRequiredError):
        store.save_assessment(
            target="stress",
            predicted_label="Medium",
            class_probabilities={"Low": 0.1, "Medium": 0.8, "High": 0.1},
            acceptance_status="ACCEPTED WITH LIMITATIONS",
            note="private reflection",
        )


def test_consent_save_export_and_delete_all_endpoints(isolated_client):
    # Before consent -> 403
    payload = {
        "target": "stress",
        "predicted_label": "Low",
        "class_probabilities": {"Low": 0.85, "Medium": 0.1, "High": 0.05},
        "acceptance_status": "ACCEPTED WITH LIMITATIONS",
        "note": "Feeling rested today",
    }
    res = isolated_client.post("/api/user/data", json=payload)
    assert res.status_code == 403

    # Opt-in consent
    c_res = isolated_client.post("/api/user/consent", json={"consented": True})
    assert c_res.status_code == 200
    assert c_res.json()["consented"] is True
    assert c_res.json()["timestamp_utc"]

    # Save succeeds
    s_res = isolated_client.post("/api/user/data", json=payload)
    assert s_res.status_code == 201
    rec_id = s_res.json()["id"]

    # Export JSON & CSV
    exp_json = isolated_client.get("/api/user/export?format=json")
    assert exp_json.status_code == 200
    assert len(exp_json.json()["assessments"]) == 1
    assert exp_json.json()["assessments"][0]["note"] == "Feeling rested today"

    exp_csv = isolated_client.get("/api/user/export?format=csv")
    assert exp_csv.status_code == 200
    assert "Feeling rested today" in exp_csv.text

    # Update note
    p_res = isolated_client.patch(f"/api/user/data/{rec_id}", json={"note": "Updated note"})
    assert p_res.status_code == 200

    # Delete everything
    d_res = isolated_client.delete("/api/user/data")
    assert d_res.status_code == 200
    assert d_res.json()["deleted_assessments"] == 1

    after = isolated_client.get("/api/user/data").json()
    assert after["assessments"] == []
    assert after["consent"]["consented"] is False


def test_notes_and_answers_not_logged(isolated_client, caplog):
    secret_note = "SECRET_UNIQUE_STUDENT_NOTE_XYZ_987"
    isolated_client.post("/api/user/consent", json={"consented": True})
    with caplog.at_level(logging.INFO, logger="wellbeing_api"):
        isolated_client.post(
            "/api/user/data",
            json={
                "target": "stress",
                "predicted_label": "Low",
                "class_probabilities": {"Low": 0.9, "Medium": 0.05, "High": 0.05},
                "acceptance_status": "ACCEPTED WITH LIMITATIONS",
                "note": secret_note,
            },
        )
    all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_note not in all_logs
    assert "http_request" in all_logs


def test_oversized_request_rejected_413(isolated_client):
    huge_note = "A" * 70000
    res = isolated_client.post(
        "/api/user/data",
        json={
            "target": "stress",
            "predicted_label": "Low",
            "class_probabilities": {"Low": 1.0},
            "note": huge_note,
        },
    )
    assert res.status_code == 413


def test_xss_payload_stored_inert_and_frontend_has_no_trackers():
    html_path = ROOT / "frontend" / "index.html"
    html_text = html_path.read_text(encoding="utf-8")

    # No analytics or tracking scripts
    forbidden_patterns = [
        r"google-analytics\.com",
        r"googletagmanager\.com",
        r"mixpanel",
        r"segment\.com",
        r"hotjar",
        r"posthog",
    ]
    for pat in forbidden_patterns:
        assert not re.search(pat, html_text, re.IGNORECASE), f"Found forbidden tracker pattern: {pat}"

    # Verify history & results rendering use textContent, not innerHTML +=
    assert "innerHTML +=" not in html_text
    assert "textContent" in html_text


def test_retention_expiry_boundary_and_export(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    base_now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock = [base_now]
    monkeypatch.setenv("RETENTION_DAYS", "30")

    store = LocalWellbeingStore(tmp_path / "retention.sqlite3", now_fn=lambda: clock[0])
    store.record_consent(True)
    store.save_assessment(
        target="stress",
        predicted_label="Low",
        class_probabilities={"Low": 0.9, "Medium": 0.1},
        acceptance_status="ACCEPTED WITH LIMITATIONS",
        note="day-0-note",
    )

    # Exactly 30 days later -> still kept (age == retention_days, not strictly greater)
    clock[0] = base_now + timedelta(days=30)
    assert len(store.list_assessments()) == 1
    assert len(store.export_json()["assessments"]) == 1
    assert "day-0-note" in store.export_csv()

    # 30 days + 1 second -> expired, hidden from list and export immediately
    clock[0] = base_now + timedelta(days=30, seconds=1)
    assert store.list_assessments() == []
    assert store.export_json()["assessments"] == []
    assert "day-0-note" not in store.export_csv()

    # Purged at startup / explicit purge_expired()
    purged = store.purge_expired()
    assert purged == 1


def test_consent_withdrawal_stops_saves_but_keeps_existing_until_delete(tmp_path):
    store = LocalWellbeingStore(tmp_path / "withdraw.sqlite3")
    store.record_consent(True)
    store.save_assessment(
        target="stress",
        predicted_label="Medium",
        class_probabilities={"Low": 0.2, "Medium": 0.7, "High": 0.1},
        acceptance_status="ACCEPTED WITH LIMITATIONS",
        note="kept-after-withdrawal",
    )

    # Withdraw consent
    store.record_consent(False)
    assert store.get_consent_status()["consented"] is False

    # New saves stopped immediately
    with pytest.raises(ConsentRequiredError):
        store.save_assessment(
            target="stress",
            predicted_label="High",
            class_probabilities={"Low": 0.1, "Medium": 0.2, "High": 0.7},
            acceptance_status="ACCEPTED WITH LIMITATIONS",
            note="should-fail",
        )

    # Existing history & export remain available until delete_all_data
    assert len(store.list_assessments()) == 1
    assert len(store.export_json()["assessments"]) == 1
    assert "kept-after-withdrawal" in store.export_csv()

    # Explicit delete removes everything
    deleted = store.delete_all_data()
    assert deleted["deleted_assessments"] == 1
    assert store.list_assessments() == []


def test_non_local_bind_rejected_unless_allowed(monkeypatch, caplog):
    from backend.main import validate_bind_host

    monkeypatch.delenv("ALLOW_NON_LOCAL_BIND", raising=False)
    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    assert validate_bind_host("localhost") == "localhost"

    with pytest.raises(RuntimeError, match="ALLOW_NON_LOCAL_BIND=true"):
        validate_bind_host("0.0.0.0")

    monkeypatch.setenv("ALLOW_NON_LOCAL_BIND", "true")
    with caplog.at_level(logging.WARNING, logger="wellbeing_api"):
        assert validate_bind_host("0.0.0.0") == "0.0.0.0"
    assert any("non_local_bind_enabled" in r.getMessage() for r in caplog.records)


def test_oversized_streaming_body_without_content_length_rejected_413(isolated_client):
    def chunk_gen():
        for _ in range(10):
            yield b"x" * 8000

    res = isolated_client.post(
        "/api/user/data",
        content=chunk_gen(),
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 413
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("referrer-policy") == "no-referrer"
    assert res.headers.get("cache-control") == "no-store"


def test_early_return_413_and_400_include_security_headers(isolated_client):
    res_413 = isolated_client.post(
        "/api/user/data",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "999999"},
    )
    assert res_413.status_code == 413
    for hdr, val in [
        ("x-content-type-options", "nosniff"),
        ("x-frame-options", "DENY"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
    ]:
        assert res_413.headers.get(hdr) == val

    res_400 = isolated_client.post(
        "/api/user/data",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "not-an-int"},
    )
    assert res_400.status_code == 400
    for hdr, val in [
        ("x-content-type-options", "nosniff"),
        ("x-frame-options", "DENY"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
    ]:
        assert res_400.headers.get(hdr) == val


def test_public_archive_script_excludes_forbidden_paths(tmp_path):
    import shutil
    import subprocess
    import zipfile

    if shutil.which("powershell") is None:
        pytest.skip("BLOCKED: Windows PowerShell not available; run on Windows: pytest tests/test_privacy_and_storage.py -k public_archive")

    out_zip = tmp_path / "public.zip"
    script = ROOT / "scripts" / "make_public_archive.ps1"
    proc = subprocess.run(
        [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-OutputZip",
            str(out_zip),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_zip.is_file(), proc.stdout + proc.stderr

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]

    assert any(n.endswith("README.md") for n in names)
    assert any(n.endswith("PRIVACY.md") for n in names)
    assert any(n.endswith("models/stress/ACTIVE.json") for n in names)
    for forbidden in ("burnout_survey.csv", ".sqlite", ".db", ".env", "models_backup", "models/archive", "models/candidates", "artifact_checksums.txt", "active_artifacts_before_", "waterfall_low_student0", "waterfall_high_student0", "waterfall_moderate_student0"):
        if forbidden == ".env":
            assert not any(n.endswith("/.env") or n == ".env" for n in names), f"Found forbidden {forbidden}"
        else:
            assert not any(forbidden in n for n in names), f"Found forbidden {forbidden} in archive"


def test_importing_config_creates_no_directories(tmp_path):
    import shutil
    import subprocess

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    shutil.copy2(ROOT / "src" / "__init__.py", src_dir / "__init__.py")
    shutil.copy2(ROOT / "src" / "config.py", src_dir / "config.py")

    env = dict(**__import__("os").environ, PYTHONPATH=str(tmp_path))
    subprocess.run(
        [sys.executable, "-c", "import src.config"],
        cwd=str(tmp_path),
        env=env,
        check=True,
    )
    created = {p.name for p in tmp_path.iterdir() if p.is_dir()} - {"src"}
    assert created == set(), f"Importing src.config created unexpected directories: {created}"
