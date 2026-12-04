"""Unit tests for the export_conversation endpoint on FlaskAppWrapper.

Strategy: guard the import of FlaskAppWrapper with importorskip — the class
lives in app.py which pulls in the full LLM stack at module level.  When the
stack is present (CI, the chat image) these tests run in full; on a minimal dev
env they are skipped rather than erroring.

Test approach follows test_rename_conversation.py:
  - Instantiate FlaskAppWrapper with object.__new__ to skip __init__
  - Stub only the attributes export_conversation() touches (pg_config)
  - Patch psycopg2.connect so no real DB is needed
  - Call the method directly inside app.test_request_context
  - Assert status codes, headers, and response content
"""
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# Guard: skip the whole module if the LLM stack is not installed
FlaskAppWrapper = pytest.importorskip(
    "src.interfaces.chat_app.app",
    reason="app.py requires the full LLM stack",
).FlaskAppWrapper

from flask import Flask


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wrapper():
    """Minimal FlaskAppWrapper stub — only pg_config is set."""
    app = Flask(__name__)
    app.secret_key = "test-secret"
    wrapper = object.__new__(FlaskAppWrapper)
    wrapper.app = app
    wrapper.pg_config = {
        "host": "localhost", "port": 5432,
        "database": "archi", "user": "archi", "password": "test",
    }
    return app, wrapper


_SENTINEL = object()

def _call(wrapper, query_params, *, meta_row=_SENTINEL, history_rows=None):
    """
    Call export_conversation() with psycopg2 patched.
    Returns (response_data, http_status_code, content_type, content_disposition).
    """
    app = wrapper.app
    mock_cursor = MagicMock()
    
    # Default meta row: (conversation_id, title, created_at)
    if meta_row is _SENTINEL:
        meta_row = (1, "Test Conversation", datetime(2024, 1, 15, 10, 30, 0))
    
    # Default history rows: [(sender, content, message_id, feedback, comment_count, model_used, playbook_name)]
    if history_rows is None:
        history_rows = [
            ("User", "What is CMS?", 1, None, 0, None, None),
            ("archi", "CMS is the Compact Muon Solenoid experiment.", 2, None, 0, "openai/gpt-4", None),
        ]
    
    mock_cursor.fetchone.return_value = meta_row
    mock_cursor.fetchall.return_value = history_rows
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor

    with patch("src.interfaces.chat_app.app.psycopg2.connect", return_value=mock_conn), \
         patch("src.interfaces.chat_app.app._query_convo_history_rows", return_value=history_rows):
        with app.test_request_context(
            "/api/export_conversation",
            method="GET",
            query_string=query_params,
        ):
            response = FlaskAppWrapper.export_conversation(wrapper)

    if isinstance(response, tuple):
        resp_obj, status = response
    else:
        resp_obj = response
        status = resp_obj.status_code

    content_type = resp_obj.headers.get("Content-Type", "")
    content_disposition = resp_obj.headers.get("Content-Disposition", "")
    
    # Errors from the endpoint are returned as (jsonify(...), status_code) tuples,
    # so resp_obj might be a Response in those cases too; use get_json() to parse.
    # For success JSON exports the response body is a raw JSON string; return as text.
    if isinstance(response, tuple) and "application/json" in content_type:
        return resp_obj.get_json(), status, content_type, content_disposition
    
    # For file downloads (success), return raw data as text
    return resp_obj.get_data(as_text=True), status, content_type, content_disposition


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

class TestExportConversationHappyPath:

    def test_markdown_export_returns_200_with_md_file(self):
        _, wrapper = _make_wrapper()
        data, status, content_type, disposition = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client", "format": "md"},
        )
        assert status == 200
        assert "text/markdown" in content_type
        assert ".md" in disposition
        assert "# Test Conversation" in data
        assert "**You**" in data
        assert "What is CMS?" in data
        assert "**archi**" in data
        assert "CMS is the Compact Muon Solenoid experiment." in data

    def test_json_export_returns_200_with_json_file(self):
        _, wrapper = _make_wrapper()
        data, status, content_type, disposition = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client", "format": "json"},
        )
        assert status == 200
        assert "application/json" in content_type
        assert ".json" in disposition
        
        parsed = json.loads(data)
        assert parsed["conversation_id"] == 1
        assert parsed["title"] == "Test Conversation"
        assert "created_at" in parsed
        assert len(parsed["messages"]) == 2
        assert parsed["messages"][0]["sender"] == "User"
        assert parsed["messages"][0]["content"] == "What is CMS?"
        assert parsed["messages"][1]["sender"] == "archi"
        assert parsed["messages"][1]["content"] == "CMS is the Compact Muon Solenoid experiment."

    def test_format_defaults_to_md_when_omitted(self):
        _, wrapper = _make_wrapper()
        data, status, content_type, disposition = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client"},
        )
        assert status == 200
        assert "text/markdown" in content_type
        assert ".md" in disposition

    def test_safe_filename_from_title_with_special_chars(self):
        _, wrapper = _make_wrapper()
        meta_row = (1, "My Research: CMS & ATLAS (2024)", datetime(2024, 1, 15))
        data, status, content_type, disposition = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client", "format": "md"},
            meta_row=meta_row,
        )
        assert status == 200
        # Special characters should be stripped from filename
        assert "filename=" in disposition
        assert "My_Research_CMS_ATLAS_2024" in disposition or "My_Research" in disposition

    def test_created_at_included_in_markdown(self):
        _, wrapper = _make_wrapper()
        meta_row = (1, "Test", datetime(2024, 1, 15, 10, 30, 0))
        data, status, content_type, disposition = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client", "format": "md"},
            meta_row=meta_row,
        )
        assert status == 200
        assert "2024-01-15" in data


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestExportConversationValidation:

    def test_missing_conversation_id_returns_400(self):
        _, wrapper = _make_wrapper()
        data, status, _, _ = _call(
            wrapper,
            {"client_id": "test-client", "format": "md"},
        )
        assert status == 400
        assert "conversation_id" in data["error"].lower()

    def test_missing_client_id_and_no_session_returns_400(self):
        """No ownership token at all must be rejected before hitting the DB."""
        _, wrapper = _make_wrapper()
        data, status, _, _ = _call(
            wrapper,
            {"conversation_id": 1, "format": "md"},
        )
        assert status == 400
        assert "client_id" in data["error"].lower()

    def test_unknown_format_returns_400(self):
        """Format must be 'md' or 'json'."""
        _, wrapper = _make_wrapper()
        data, status, _, _ = _call(
            wrapper,
            {"conversation_id": 1, "client_id": "test-client", "format": "xml"},
        )
        assert status == 400
        assert "format" in data["error"].lower()


# ---------------------------------------------------------------------------
# Not-found test
# ---------------------------------------------------------------------------

class TestExportConversationNotFound:

    def test_conversation_not_found_returns_404(self):
        """fetchone returns None when conversation doesn't exist or isn't owned by caller."""
        _, wrapper = _make_wrapper()
        data, status, _, _ = _call(
            wrapper,
            {"conversation_id": 999, "client_id": "wrong-client", "format": "md"},
            meta_row=None,  # Simulate no row found
        )
        assert status == 404
        assert "not found" in data["error"].lower()


# ---------------------------------------------------------------------------
# Session-based authentication test
# ---------------------------------------------------------------------------

class TestExportConversationAuthenticated:

    def test_authenticated_user_bypasses_client_id_requirement(self):
        """When user_id is in session, client_id becomes optional."""
        app, wrapper = _make_wrapper()
        
        mock_cursor = MagicMock()
        meta_row = (1, "Test", datetime(2024, 1, 15))
        history_rows = [("User", "Hello", 1, None, 0, None, None)]
        mock_cursor.fetchone.return_value = meta_row
        mock_cursor.fetchall.return_value = history_rows
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        with patch("src.interfaces.chat_app.app.psycopg2.connect", return_value=mock_conn), \
             patch("src.interfaces.chat_app.app._query_convo_history_rows", return_value=history_rows):
            with app.test_request_context(
                "/api/export_conversation",
                method="GET",
                query_string={"conversation_id": 1, "format": "md"},
            ):
                from flask import session
                session["user"] = {"id": "user-123"}
                response = FlaskAppWrapper.export_conversation(wrapper)

        status = response.status_code if hasattr(response, 'status_code') else response[1]
        assert status == 200
