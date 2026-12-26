"""Check HTTP request validation and security hardening without starting a listener."""
import base64
from email.message import Message
import hashlib
from io import BytesIO
from pathlib import Path
import re
import tempfile
import unittest

import serve
from serve import Handler


class PageTest(unittest.TestCase):
    def test_content_policy_names_the_inline_script(self):
        page = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?![^>]*\ssrc=)[^>]*>(.*?)</script>", page, re.S)
        policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]*)"', page)[1]
        hashes = [f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'" for s in scripts]
        self.assertEqual(hashes, re.findall(r"'sha256-[^']*'", policy))
        self.assertEqual(hashes, re.findall(r"'sha256-[^']*'", serve.HTTP_CSP))
        for script in scripts:
            self.assertNotRegex(script, r"""["'][\w./-]+\.(mjs|css|wasm)["']""")   # pages.yml rewrites these, and so the hash


class LocalRequestTest(unittest.TestCase):
    def accepted(self, host_headers):
        handler = Handler.__new__(Handler)
        handler.raw_requestline = b"GET / HTTP/1.1\r\n"
        handler.rfile = BytesIO(host_headers + b"\r\n")
        handler.wfile = BytesIO()
        handler.client_address = ("127.0.0.1", 44321)
        handler.log_message = lambda *args: None
        return handler.parse_request()

    def run_post(self, path, headers, body=b""):
        handler = Handler.__new__(Handler)
        handler.path = path
        handler.headers = Message()
        for k, v in headers:
            handler.headers[k] = v
        handler.rfile = BytesIO(body)
        replies = []
        handler.reply = lambda status, payload: replies.append((status, payload))
        handler.do_POST()
        return replies[-1]

    def test_loopback_and_forwarded_ports(self):
        for host in (b"127.0.0.1:8773", b"localhost:9876", b"[::1]"):
            with self.subTest(host=host):
                self.assertTrue(self.accepted(b"Host: " + host + b"\r\n"))

    def test_requires_one_loopback_host(self):
        for headers in (b"", b"Host: example.org\r\n", b"Host: localhost\r\nHost: localhost\r\n"):
            with self.subTest(headers=headers):
                self.assertFalse(self.accepted(headers))

    def test_security_headers_and_disabled_directory_listing(self):
        handler = Handler.__new__(Handler)
        sent = []
        errors = []
        handler._headers_buffer = []
        handler.wfile = BytesIO()
        handler.send_header = lambda k, v: sent.append((k, v))
        handler.send_error = lambda code, msg=None: errors.append((code, msg))
        handler.request_version = "HTTP/1.1"
        handler.end_headers()
        hdrs = dict(sent)
        self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")
        self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(hdrs.get("Referrer-Policy"), "no-referrer")
        self.assertIn("frame-ancestors 'none'", hdrs.get("Content-Security-Policy", ""))
        self.assertIsNone(handler.list_directory("."))
        self.assertEqual(errors, [(404, "Not found")])

    def test_translate_path_blocks_traversal_symlink_and_nul(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "web"
            root.mkdir()
            (root / "index.html").write_text("ok", encoding="utf-8")
            secret = Path(tmp) / "secret.txt"
            secret.write_text("no", encoding="utf-8")
            (root / "escape.txt").symlink_to(secret)
            handler = Handler.__new__(Handler)
            handler.directory = str(root)
            self.assertEqual(Path(handler.translate_path("/index.html")).resolve(), (root / "index.html").resolve())
            for bad in ("/../secret.txt", "/%2e%2e/secret.txt", "/escape.txt", "/%00"):
                with self.subTest(path=bad):
                    self.assertFalse(Path(handler.translate_path(bad)).exists())

    def test_post_origin_content_length_and_concurrency_checks(self):
        # Cross-origin and empty Origin rejected
        for origin in ("http://evil.example", "null", ""):
            status, _ = self.run_post("/api/smiles", [("Host", "localhost:8773"), ("Origin", origin), ("Content-Type", "application/json")])
            self.assertEqual(status, 403)
        # Missing, invalid, and oversized Content-Length rejected
        status, _ = self.run_post("/api/smiles", [("Host", "LOCALHOST:8773"), ("Origin", "http://localhost:8773"), ("Content-Type", "application/json")])
        self.assertEqual(status, 411)
        for bad_len in ("abc", "1_000", "+5", "0", "-1"):
            status, _ = self.run_post("/api/smiles", [("Host", "localhost:8773"), ("Content-Type", "application/json"), ("Content-Length", bad_len)])
            self.assertEqual(status, 400)
        status, _ = self.run_post("/api/smiles", [("Host", "localhost:8773"), ("Content-Type", "application/json"), ("Content-Length", "2000000")])
        self.assertEqual(status, 413)
        # Semaphore rejects concurrent heavy requests with 503 before reading body
        self.assertTrue(serve.HEAVY_POST_LIMIT.acquire(blocking=False))
        self.assertTrue(serve.HEAVY_POST_LIMIT.acquire(blocking=False))
        try:
            status, _ = self.run_post("/api/smiles", [("Host", "localhost:8773"), ("Content-Type", "application/json"), ("Content-Length", "15")], b'{"smiles":"O"}')
            self.assertEqual(status, 503)
        finally:
            serve.HEAVY_POST_LIMIT.release()
            serve.HEAVY_POST_LIMIT.release()

    def test_validate_multiplicity_and_electron_parity(self):
        ch3 = {"elements": ["C", "H", "H", "H"],
               "coordinates": [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.935, 0.0], [-0.54, -0.935, 0.0]],
               "charge": 0, "multiplicity": 2, "task": "energy", "model": "so3lr-tauri-s", "device": "cpu"}
        self.assertEqual(serve.validate(ch3)["multiplicity"], 2)
        o2 = {"elements": ["O", "O"], "coordinates": [[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]],
              "charge": 0, "multiplicity": 3, "task": "energy", "model": "so3lr-tauri-s", "device": "cpu"}
        self.assertEqual(serve.validate(o2)["multiplicity"], 3)
        for bad in (
            {**ch3, "multiplicity": 1},
            {**o2, "multiplicity": 2},
            {**o2, "multiplicity": 0},
            {**o2, "multiplicity": 12},
            {**o2, "multiplicity": 3, "pbc": True, "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                serve.validate(bad)
