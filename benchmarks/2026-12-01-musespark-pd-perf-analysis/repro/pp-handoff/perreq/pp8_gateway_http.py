"""Exercise the installed MiniLB CLI on loopback with three simulated workers.

Run inside either pinned gateway image as python3 gateway_http.py PR SHA256.
The hash is for the installed policy source. No server clock is modified.
"""

import collections
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

arm, expected = sys.argv[1:]
assert __debug__ and arm in ("32", "45")
policy = Path(importlib.util.find_spec("sglang_router.mini_lb_policy").origin)
assert hashlib.sha256(policy.read_bytes()).hexdigest() == expected
assert not any(k.startswith("SGLANG_MINI_LB_") for k in os.environ)
workers = {
    "P": ("127.0.0.1", 30001),
    "A": ("127.0.0.1", 30002),
    "B": ("127.0.0.2", 30002),
}
urls = {role: f"http://{addr[0]}:{addr[1]}" for role, addr in workers.items()}
local = "http://127.0.0.1:30000"
loads = {"P": (0, 0), "A": (0, 0), "B": (1000000, 0)}
counts = collections.Counter()
seen = []
cid = "load-session"
path = "/v1/chat/completions"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, data, stream=False):
        body = json.dumps(data).encode()
        if stream:
            body = b"data: " + body + b"\n\ndata: [DONE]\n\n"
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/event-stream" if stream else "application/json"
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        role = self.server.role
        if self.path.startswith("/v1/loads?"):
            used, waiting = loads[role]
            self.answer(
                {
                    "loads": [
                        {
                            "num_running_reqs": 0,
                            "num_used_tokens": used,
                            "num_waiting_reqs": waiting,
                            "num_waiting_uncached_tokens": 0,
                        }
                    ]
                }
            )
            counts[(role, used, waiting)] += 1
        elif self.path in ("/server_info", "/health", "/health_generate"):
            self.answer({"internal_states": [{}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != path:
            return self.send_error(404)
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        role = self.server.role
        seen.append(
            (
                role,
                self.headers.get("X-Correlation-ID"),
                req["bootstrap_room"],
                req["bootstrap_host"],
                req["bootstrap_port"],
            )
        )
        self.answer(
            {
                "role": role,
                "meta_info": {"dp_rank": 0},
                "choices": [{"delta": {"content": role}, "index": 0}],
            },
            req["stream"],
        )


def poll_both():
    deadline = time.monotonic() + 45
    while any(counts[(role,) + state] < 2 for role, state in loads.items()):
        assert router.poll() is None and time.monotonic() < deadline, counts
        time.sleep(0.2)
    time.sleep(0.25)


def chat(stream):
    body = json.dumps(
        {
            "model": "synthetic",
            "messages": [{"role": "user", "content": "m" * 800000}],
            "stream": stream,
        }
    ).encode()
    headers = {"X-Correlation-ID": cid, "Content-Type": "application/json"}
    r = urllib.request.Request(local + path, data=body, headers=headers)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        r, timeout=30
    ) as resp:
        assert resp.status == 200
        data = resp.read()
    if stream:
        assert b"data: [DONE]" in data
        data = next(x[6:] for x in data.splitlines() if x.startswith(b"data: {"))
    role = json.loads(data)["role"]
    assert role in ("A", "B")
    assert sorted(row[0] for row in seen) == sorted(("P", role)), seen
    assert all(
        x[1] == cid and x[2] is not None and x[3:] == ("127.0.0.1", 8998) for x in seen
    ), seen
    assert seen[0][2] == seen[1][2]
    seen.clear()
    return role


servers = []
for name, addr in workers.items():
    server = ThreadingHTTPServer(addr, Handler)
    server.role = name
    servers.append(server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
env = dict(
    os.environ,
    SGLANG_MINI_LB_DECODE_SESSION_AFFINITY="1",
    SGLANG_MINI_LB_DECODE_LOAD_METRIC="decode_resident_kv",
    SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER="1.25",
    SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS="60",
    SGLANG_MINI_LB_LOAD_POLL_INTERVAL_SECS="0.5",
    SGLANG_TIMEOUT_KEEP_ALIVE="900",
)
cmd = [
    sys.executable,
    "-m",
    "sglang_router.launch_router",
    "--pd-disaggregation",
    "--mini-lb",
    "--mini-lb-policy",
    "session_affinity",
    "--request-timeout-secs",
    "1800",
    "--prefill",
    urls["P"],
    "8998",
    "--decode",
    urls["A"],
    "--decode",
    urls["B"],
    "--host",
    "127.0.0.1",
    "--port",
    "30000",
]
router = subprocess.Popen(cmd, env=env)
try:
    poll_both()
    first = chat(False)
    assert first == "A", first
    start = time.monotonic()
    loads["A"] = (1600000, 0)
    poll_both()
    time.sleep(max(0, 182 - (time.monotonic() - start)))
    elapsed = time.monotonic() - start
    assert 180 <= elapsed < 240
    second = chat(True)
    assert second == ("A" if arm == "45" else "B"), second
    peer = "B" if second == "A" else "A"
    loads[second] = (loads[second][0], 129)
    poll_both()
    third = chat(False)
    assert third == peer, third
    print(
        "HTTP_CHECK_OK",
        arm,
        expected,
        round(elapsed, 2),
        first,
        second,
        third,
        flush=True,
    )
finally:
    router.terminate()
    router.wait(timeout=20)
    for server in servers:
        server.shutdown()
        server.server_close()
