"""Check HTTP request validation without starting a listener."""
import base64
import hashlib
from io import BytesIO
from pathlib import Path
import re
import unittest

from serve import Handler


class PageTest(unittest.TestCase):
    def test_content_policy_names_the_inline_script(self):
        page = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?![^>]*\ssrc=)[^>]*>(.*?)</script>", page, re.S)
        policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]*)"', page)[1]
        self.assertEqual([f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'" for s in scripts],
                         re.findall(r"'sha256-[^']*'", policy))
        for script in scripts:
            self.assertNotRegex(script, r"""["'][\w./-]+\.(mjs|css)["']""")   # pages.yml rewrites these, and so the hash


class LocalRequestTest(unittest.TestCase):
    def accepted(self, host_headers):
        handler = Handler.__new__(Handler)
        handler.raw_requestline = b"GET / HTTP/1.1\r\n"
        handler.rfile = BytesIO(host_headers + b"\r\n")
        handler.wfile = BytesIO()
        handler.client_address = ("127.0.0.1", 44321)
        handler.log_message = lambda *args: None
        return handler.parse_request()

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
        self.assertIn("frame-ancestors 'none'", hdrs.get("Content-Security-Policy", ""))
        self.assertIsNone(handler.list_directory("."))
        self.assertEqual(errors, [(404, "Not found")])
