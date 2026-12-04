"""Tiny stdlib REST API for local demos.

Run after building an index:
    python -m legal_ai_workflow.api --port 8000
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .feedback import FeedbackLearner, PreferenceStore
from .generation import DraftGenerator
from .retrieval import VectorStore


class WorkflowHandler(BaseHTTPRequestHandler):
    index_dir = Path("data/index")
    preferences_path = Path("data/preferences.json")
    feedback_log_path = Path("data/feedback_events.jsonl")
    max_request_bytes = 1_000_000

    def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._json({"status": "ok"})
        else:
            self._json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802 - stdlib hook name
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            if not isinstance(payload, dict):
                raise ValueError("JSON request body must be an object")
            if parsed.path == "/draft":
                self._draft(payload)
            elif parsed.path == "/feedback":
                self._feedback(payload)
            else:
                self._json({"error": "not found"}, status=404)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, status=400)
        except FileNotFoundError as exc:
            self._json({"error": str(exc)}, status=404)
        except Exception as exc:
            self._json({"error": str(exc)}, status=500)

    def _draft(self, payload: dict[str, object]) -> None:
        query = str(payload.get("query") or "Prepare a first-pass internal memo.")
        top_k = int(payload.get("top_k", 6))
        min_score = float(payload.get("min_score", 0.0))
        min_confidence = payload.get("min_confidence")
        min_confidence_value = float(min_confidence) if min_confidence is not None else None
        use_llm = payload.get("use_llm", False)
        if not isinstance(use_llm, bool):
            raise ValueError("use_llm must be a boolean")
        store = VectorStore.load(self.index_dir)
        evidence = store.query(query, top_k=top_k, min_score=min_score, min_confidence=min_confidence_value)
        preferences = PreferenceStore.load(self.preferences_path)
        draft = DraftGenerator(use_llm=use_llm).generate(query, evidence, preferences)
        self._json({"draft": draft, "evidence": [item.to_dict() for item in evidence]})

    def _feedback(self, payload: dict[str, object]) -> None:
        original = payload.get("original")
        edited = payload.get("edited")
        if not isinstance(original, str) or not original.strip():
            raise ValueError("original must be a non-empty file path")
        if not isinstance(edited, str) or not edited.strip():
            raise ValueError("edited must be a non-empty file path")
        store = FeedbackLearner().learn_from_files(original, edited, self.preferences_path, self.feedback_log_path)
        self._json({"preferences": store.to_prompt_rules()})

    def _read_json(self) -> dict[str, object]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length header is required")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("Content-Length must be an integer") from exc
        if length < 0 or length > self.max_request_bytes:
            raise ValueError(f"Request body must be between 0 and {self.max_request_bytes} bytes")
        body = self.rfile.read(length).decode("utf-8")
        try:
            return json.loads(body or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Request body must contain valid UTF-8 JSON") from exc

    def _json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--preferences", default="data/preferences.json")
    parser.add_argument("--feedback-log", default="data/feedback_events.jsonl")
    args = parser.parse_args()
    WorkflowHandler.index_dir = Path(args.index_dir)
    WorkflowHandler.preferences_path = Path(args.preferences)
    WorkflowHandler.feedback_log_path = Path(args.feedback_log)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), WorkflowHandler)
    print(f"serving on http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":  # pragma: no cover
    main()
