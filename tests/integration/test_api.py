"""API integration tests.

These run the real application against a real SQLite database and the real
worker thread pool -- only the language model is stubbed out. That boundary is
deliberate: everything below it is deterministic and must not regress, while
LLM output is non-deterministic and belongs in ``requires_llm`` tests.
"""

from __future__ import annotations

import json

import pytest

from tests.conftest import AYAH


def _drain(client, job_id: str, limit: int = 400) -> list[dict]:
    """Consume the SSE stream to completion, returning the parsed events."""
    events: list[dict] = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for raw in response.iter_lines():
            if not raw.startswith("data:"):
                continue
            events.append(json.loads(raw[5:]))
            if events[-1]["status"] in ("complete", "failed"):
                break
            if len(events) >= limit:
                pytest.fail("SSE stream did not terminate")
    return events


# --------------------------------------------------------------------------
# System endpoints
# --------------------------------------------------------------------------


class TestSystem:
    def test_health(self, client):
        assert client.get("/api/health").json() == {"status": "ok"}

    def test_system_reports_capabilities(self, client):
        body = client.get("/api/system").json()
        assert "markdown" in body["formats"]
        assert any(lang["code"] == "ar" for lang in body["languages"])
        # The UI needs this to warn before the user waits through a job.
        assert set(body["providers"]) >= {"transcription", "morphology", "llm"}

    def test_unknown_job_is_404_not_500(self, client):
        response = client.get("/api/jobs/nope")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "job_not_found"

    def test_errors_never_leak_a_traceback(self, client):
        body = client.get("/api/jobs/nope").text
        assert "Traceback" not in body
        assert "File \"" not in body


# --------------------------------------------------------------------------
# Job submission
# --------------------------------------------------------------------------


class TestJobValidation:
    def test_requires_url_or_text(self, client):
        assert client.post("/api/jobs", json={}).status_code == 422

    def test_rejects_both_url_and_text(self, client):
        response = client.post(
            "/api/jobs", json={"url": "https://example.com/a", "text": "x"}
        )
        assert response.status_code == 422

    def test_rejects_non_http_url(self, client):
        response = client.post("/api/jobs", json={"url": "file:///etc/passwd"})
        assert response.status_code == 422

    def test_offline_mode_refuses_downloads(self, settings, client):
        settings.offline = True
        response = client.post("/api/jobs", json={"url": "https://example.com/a"})
        assert response.status_code == 403

    def test_empty_upload_is_rejected(self, client):
        response = client.post(
            "/api/jobs/upload", files={"file": ("empty.mp3", b"", "audio/mpeg")}
        )
        assert response.status_code == 422

    def test_upload_over_the_limit_is_rejected(self, settings, client):
        settings.storage.max_upload_mb = 1
        payload = b"\0" * (2 * 1024 * 1024)
        response = client.post(
            "/api/jobs/upload", files={"file": ("big.wav", payload, "audio/wav")}
        )
        assert response.status_code == 413


# --------------------------------------------------------------------------
# The full asynchronous flow
# --------------------------------------------------------------------------


class TestJobFlow:
    def test_text_job_streams_progress_and_completes(self, client):
        response = client.post("/api/jobs", json={"text": AYAH, "language": "ar"})
        assert response.status_code == 202
        job_id = response.json()["id"]
        assert response.json()["status"] in ("pending", "running")

        events = _drain(client, job_id)

        assert events[-1]["status"] == "complete"
        assert events[-1]["percent"] == 100
        # The brief's requirement: the user must see named stages, not a
        # frozen spinner. One event is not progress.
        assert len({e["stage"] for e in events}) > 1
        # Progress must never go backwards.
        percents = [e["percent"] for e in events]
        assert percents == sorted(percents)

    def test_completed_job_exposes_its_document(self, client):
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        document = client.get(f"/api/jobs/{job_id}/document").json()
        assert document["language"]["code"] == "ar"
        assert document["lines"]

        # Rule-based analysis must survive even with no LLM at all.
        tokens = document["lines"][0]["tokens"]
        glosses = [t["literal_meaning"]["value"] for t in tokens if t.get("literal_meaning")]
        assert glosses, "the lexicon should gloss this ayah without any model"

    @pytest.mark.parametrize("fmt", ["markdown", "json", "html", "anki"])
    def test_exports(self, client, fmt):
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        response = client.get(f"/api/jobs/{job_id}/export", params={"fmt": fmt})
        assert response.status_code == 200
        assert response.text.strip()

    def test_subtitles_from_untimed_text_fail_cleanly(self, client):
        """Text input has no timestamps, so this is a 422, not a crash."""
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        response = client.get(f"/api/jobs/{job_id}/export", params={"fmt": "srt"})
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "render_error"
        # A refusal without a remedy is just a dead end.
        assert error["remedy"]

    def test_download_sets_a_filename(self, client):
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        response = client.get(
            f"/api/jobs/{job_id}/export", params={"fmt": "markdown", "download": True}
        )
        assert "attachment" in response.headers["content-disposition"]

    def test_document_before_completion_is_refused(self, client):
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        response = client.get(f"/api/jobs/{job_id}/document")
        # Either it finished already or it correctly says "not yet".
        assert response.status_code in (200, 404)

    def test_listing_and_deletion(self, client):
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        listed = client.get("/api/jobs").json()["jobs"]
        assert any(job["id"] == job_id for job in listed)

        assert client.delete(f"/api/jobs/{job_id}").status_code == 204
        assert client.get(f"/api/jobs/{job_id}").status_code == 404

    def test_sse_on_an_already_finished_job_returns_immediately(self, client):
        """A late subscriber must still learn the outcome, not hang."""
        job_id = client.post(
            "/api/jobs", json={"text": AYAH, "language": "ar"}
        ).json()["id"]
        _drain(client, job_id)

        events = _drain(client, job_id)
        assert events[-1]["status"] == "complete"


class TestUploadSafety:
    def test_traversal_filenames_are_neutralised(self, settings):
        from lisan.api.app import _safe_filename

        for hostile in ("../../etc/passwd", "..\\..\\windows\\system32", "/abs/x.mp3"):
            safe = _safe_filename(hostile)
            assert "/" not in safe and "\\" not in safe and ".." not in safe

    def test_blank_filename_still_yields_something(self):
        from lisan.api.app import _safe_filename

        assert _safe_filename("") == "upload"
        assert _safe_filename("???") == "upload"
