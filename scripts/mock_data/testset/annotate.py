"""
annotate.py -- local browser tool to hand-check build.py's frames. Labels are saved after every change to
<root>/labels/<clip>.json. Keys are listed in the page (press ? there). Only listens on 127.0.0.1.

    python scripts/mock_data/testset/annotate.py --root data/mock_testset      # then open http://127.0.0.1:8765
"""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = None
PAGE = Path(__file__).with_name("annotate.html")
SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        p = self.path.split("?")[0].strip("/").split("/")
        if p == [""]:
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if p == ["tasks"]:
            return self._send(200, (ROOT / "tasks.json").read_bytes())
        if len(p) == 2 and p[0] == "labels" and SAFE.match(p[1]):
            f = ROOT / "labels" / f"{p[1]}.json"
            return self._send(200, f.read_bytes() if f.exists() else b"{}")
        if len(p) == 3 and p[0] == "img" and all(SAFE.match(x) for x in p[1:]):
            f = ROOT / p[1] / p[2]
            if f.exists():
                return self._send(200, f.read_bytes(), "image/jpeg")
        self._send(404, "{}")

    def do_POST(self):
        p = self.path.strip("/").split("/")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if len(p) == 2 and p[0] == "labels" and SAFE.match(p[1]):
            f = ROOT / "labels" / f"{p[1]}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(body, indent=1))
            tmp.replace(f)
            return self._send(200, '{"ok": true}')
        if p == ["fit"]:                                   # image points -> pitch metres, >= 4 landmarks
            im, pi = np.array(body["image"], float), np.array(body["pitch"], float)
            if len(im) < 4:
                return self._send(200, '{"H": null}')
            Hm, _ = cv2.findHomography(im, pi, 0)
            err = None
            if Hm is not None:                             # landmarks back into the image: residual in pixels
                q2 = np.c_[pi, np.ones(len(pi))] @ np.linalg.inv(Hm).T
                err = float(np.abs(q2[:, :2] / q2[:, 2:] - im).max()) if len(im) > 4 else 0.0
                Hm = (Hm / Hm[2, 2]).tolist()
            return self._send(200, json.dumps({"H": Hm, "max_px": err}))
        self._send(404, "{}")


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/mock_testset"))
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    ROOT = a.root.resolve()
    print(f"http://127.0.0.1:{a.port}  (labels -> {ROOT / 'labels'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
