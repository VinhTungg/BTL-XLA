"""Local HTTP server (standard library only) serving the Two-Stage Improved v2 interactive demo."""
from __future__ import annotations

import base64
from collections import OrderedDict
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image
import torch

from .artifacts import CURATED_EXAMPLES, DATASETS, ROOT
from .engine import V2DemoEngine, load_external_image

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_JSON_BYTES = 20 * 1024 * 1024  # 20 MB base64 JSON limit
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".json": "application/json; charset=utf-8",
}


def _encode_jpeg_bytes(image: Image.Image, max_side: int) -> bytes:
    img = image.convert("RGB")
    if max_side > 0 and max(img.width, img.height) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue()


class DemoController:
    """Thread-safe holder of the active V2DemoEngine with dataset switching & image cache."""

    def __init__(
        self,
        initial_dataset: str = "oxford_iiit_pets",
        *,
        root: Path = ROOT,
        data_root: Path | None = None,
        cache_dir: Path | None = None,
        device: str = "auto",
    ) -> None:
        self.root = Path(root)
        self.data_root = data_root
        self.cache_dir = cache_dir
        self.device = device
        self._lock = threading.Lock()
        self._image_cache: OrderedDict[tuple[str, str, int, int], bytes] = OrderedDict()
        self._max_cache_items = 512
        self.engine = V2DemoEngine(
            initial_dataset,
            root=self.root,
            data_root=self.data_root,
            cache_dir=self.cache_dir,
            device=self.device,
        )

    def state_payload(self) -> dict[str, Any]:
        with self._lock:
            eng = self.engine
            return {
                "active_dataset": eng.dataset_key,
                "datasets": [
                    {
                        "key": spec.key,
                        "title": spec.title,
                        "subtitle": spec.subtitle,
                        "num_classes": spec.num_classes,
                        "pool_size": spec.pool_size,
                        "validation_size": spec.validation_size,
                        "test_size": spec.test_size,
                    }
                    for spec in DATASETS.values()
                ],
                "metadata": eng.metadata,
                "classes": eng.classes,
                "curated_examples": CURATED_EXAMPLES.get(eng.dataset_key, []),
                "benchmark": eng.benchmark_summary,
            }

    def switch_dataset(self, dataset_key: str) -> dict[str, Any]:
        if dataset_key not in DATASETS:
            raise ValueError(f"Dataset không hợp lệ: {dataset_key}")
        with self._lock:
            if self.engine.dataset_key != dataset_key:
                old = self.engine
                self.engine = None  # type: ignore[assignment]
                del old
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._image_cache.clear()
                self.engine = V2DemoEngine(
                    dataset_key,
                    root=self.root,
                    data_root=self.data_root,
                    cache_dir=self.cache_dir,
                    device=self.device,
                )
        return self.state_payload()

    def list_items(self, split_name: str, class_filter: str | None, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            return self.engine.list_split_items(split_name, class_filter, limit)

    def get_image_bytes(self, kind: str, pos: int, max_side: int) -> bytes:
        max_side = max(48, min(1024, int(max_side)))
        with self._lock:
            ds_key = self.engine.dataset_key
            cache_key = (ds_key, kind, pos, max_side)
            cached = self._image_cache.get(cache_key)
            if cached is not None:
                self._image_cache.move_to_end(cache_key)
                return cached
            if kind == "pool":
                img = self.engine.raw_pool_image(pos)
            elif kind in ("validation", "test"):
                img, _ = self.engine.split_image(kind, pos)
            else:
                raise ValueError(f"Unsupported image kind: {kind}")
            data = _encode_jpeg_bytes(img, max_side)
            self._image_cache[cache_key] = data
            if len(self._image_cache) > self._max_cache_items:
                self._image_cache.popitem(last=False)
            return data

    def predict_split(self, split_name: str, position: int) -> dict[str, Any]:
        with self._lock:
            img, meta = self.engine.split_image(split_name, position)
            return self.engine.predict(img, meta)

    def predict_upload(self, filename: str, data_url: str) -> dict[str, Any]:
        if not isinstance(data_url, str) or not data_url:
            raise ValueError("Thiếu dữ liệu ảnh tải lên.")
        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
        try:
            raw = base64.b64decode(b64_part, validate=True)
        except Exception as exc:
            raise ValueError("Dữ liệu ảnh base64 không hợp lệ.") from exc
        with self._lock:
            img, meta = load_external_image(raw, filename, self.engine.dataset_key)
            return self.engine.predict(img, meta)


def create_server(controller: DemoController, host: str = "127.0.0.1", port: int = 7860) -> ThreadingHTTPServer:
    """Create a local ThreadingHTTPServer bound to host:port."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output concise
            pass

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200, cache_control: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> dict[str, Any]:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if length <= 0 or length > MAX_UPLOAD_JSON_BYTES:
                raise ValueError("Request body empty or exceeds 20 MB limit")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/" or path == "/index.html":
                    index_file = STATIC_DIR / "index.html"
                    self._send_bytes(index_file.read_bytes(), CONTENT_TYPES[".html"])
                    return

                if path.startswith("/static/"):
                    rel = path[len("/static/") :]
                    target = (STATIC_DIR / rel).resolve()
                    if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                        return
                    ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
                    self._send_bytes(target.read_bytes(), ctype)
                    return

                if path == "/api/state":
                    self._send_json(controller.state_payload())
                    return

                if path == "/api/items":
                    split_name = qs.get("split", ["validation"])[0]
                    q = qs.get("q", [""])[0]
                    limit = int(qs.get("limit", ["505"])[0])
                    limit = max(1, min(1000, limit))
                    items = controller.list_items(split_name, q, limit)
                    self._send_json({"split": split_name, "items": items})
                    return

                if path == "/api/image":
                    kind = qs.get("kind", [""])[0]
                    pos = int(qs.get("pos", ["-1"])[0])
                    size = int(qs.get("size", ["384"])[0])
                    jpg = controller.get_image_bytes(kind, pos, size)
                    self._send_bytes(jpg, "image/jpeg", cache_control="public, max-age=3600")
                    return

                self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/dataset":
                    dataset_key = str(body.get("dataset", ""))
                    self._send_json(controller.switch_dataset(dataset_key))
                    return

                if path == "/api/predict":
                    split_name = str(body.get("split", "validation"))
                    position = int(body.get("position"))
                    self._send_json(controller.predict_split(split_name, position))
                    return

                if path == "/api/predict_upload":
                    filename = str(body.get("filename", "upload.jpg"))
                    data_url = str(body.get("data_url", ""))
                    self._send_json(controller.predict_upload(filename, data_url))
                    return

                self._send_json({"error": f"Unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return ThreadingHTTPServer((host, port), Handler)
