"""Local smoke test of the session-pinning proxy: two fake sub-routers, real HTTP through the proxy."""
import asyncio, hashlib, json, os, subprocess, sys, time
import aiohttp
from aiohttp import web

PROXY = sys.argv[1]
PP, B0, B1 = 18470, 18471, 18472
HDR = "X-Correlation-ID"

def backend(idx):
    async def handle(req):
        body = await req.read()
        return web.json_response(dict(backend=idx, n=len(body), sha=hashlib.sha256(body).hexdigest()))
    async def health(req):
        return web.json_response(dict(ok=True))
    app = web.Application(client_max_size=1 << 31)
    app.router.add_get("/health", health)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app

def body(text):
    return json.dumps(dict(model="m", messages=[dict(role="system", content=text[:8192]), dict(role="user", content=text[8192:])])).encode()

async def post(s, key, text):
    b = body(text)
    h = {"Content-Type": "application/json"}
    if key: h[HDR] = key
    async with s.post("http://127.0.0.1:%d/v1/chat/completions" % PP, data=b, headers=h) as r:
        d = await r.json()
    assert d["n"] == len(b) and d["sha"] == hashlib.sha256(b).hexdigest(), "body changed in transit"
    return d["backend"]

async def run(ttl, slack):
    runners = []
    for i, port in ((0, B0), (1, B1)):
        r = web.AppRunner(backend(i)); await r.setup(); await web.TCPSite(r, "127.0.0.1", port).start(); runners.append(r)
    env = dict(os.environ, STICKY_HEADER=HDR, STICKY_WINDOW_S="60", STICKY_SUMMARY_S="1", STICKY_KEEPALIVE_S="5",
               STICKY_AFFINITY_TTL_S=str(ttl), STICKY_PREFIX_BALANCE_SLACK=str(slack),
               STICKY_PREFIX_BLOCK_CHARS="4096", STICKY_PREFIX_MIN_LEAD_BLOCKS="1")
    p = subprocess.Popen([sys.executable, PROXY, str(PP), "http://127.0.0.1:%d" % B0, "http://127.0.0.1:%d" % B1],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = {}
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(50):
                try:
                    async with s.get("http://127.0.0.1:%d/health" % PP) as r:
                        if r.status == 200: break
                except aiohttp.ClientError:
                    await asyncio.sleep(0.1)
            pre = "S" * 8192                       # the preamble every conversation shares (2 blocks)
            A = pre + "a" * 40000
            Bt = pre + "b" * 40000
            out["A1"] = await post(s, "sess-a", A)
            out["A2"] = await post(s, "sess-a", A + "more" * 3000)       # same session, longer prompt
            out["B1"] = await post(s, "sess-b", Bt)                      # unrelated: only the preamble in common
            out["C_sub_of_A"] = await post(s, "sub-c", A[:28000] + "c" * 9000)   # shares 6 blocks with A
            out["D_sub_of_B"] = await post(s, "sub-d", Bt[:28000] + "d" * 9000)
            out["E_short"] = await post(s, "sess-e", "tiny prompt")      # no whole block: by load
            subs = [await post(s, "sub-a%d" % i, A[:28000] + ("x%d" % i) * 5000) for i in range(12)]
            out["subs_of_A"] = subs
            out["nokey"] = [await post(s, None, "k" * 100) for _ in range(4)]
            if ttl < 10:
                await asyncio.sleep(ttl + 1.5)
                # after the affinity time: sess-a is new again and its fingerprints are forgotten
                out["A_after_ttl_prefix_gone"] = await post(s, "sub-z", A[:28000] + "z" * 9000)
            async with s.get("http://127.0.0.1:%d/health" % PP) as r:
                out["health"] = r.status
    finally:
        p.terminate(); log = p.communicate(timeout=10)[0]
        for r in runners: await r.cleanup()
    return out, log

def main():
    out, log = asyncio.run(run(ttl=14400, slack=4))
    print(json.dumps(out)); print("\n".join(l for l in log.splitlines() if "assign" in l or "summary" in l)[-1800:])
    a, b = out["A1"], out["B1"]
    assert out["A2"] == a, "a session must stay on its sub-router"
    assert b != a, "an unrelated new session goes to the lighter sub-router"
    assert out["C_sub_of_A"] == a and out["D_sub_of_B"] == b, "a sub-agent goes where its parent's prefix is"
    # slack 4: sub-agents of A follow A until A's sub-router carries more than 4 extra active sessions
    assert out["subs_of_A"][0] == a and (1 - a) in out["subs_of_A"], "balance slack must spill to the lighter one"
    assert sorted(set(out["nokey"])) == [0, 1] and out["health"] == 200
    out2, log2 = asyncio.run(run(ttl=2, slack=4))
    print(json.dumps(out2)); print("\n".join(l for l in log2.splitlines() if "sub-z" in l or "expired" in l)[-600:])
    assert "by=load" in [l for l in log2.splitlines() if "key=sub-z" in l][0], "forgotten prefixes must not attract"
    # The balance knob: at every slack the gap between the two sub-routers' active sessions stays within
    # slack + 1 however many sub-agents one parent starts, and a tighter slack places fewer of them by prefix.
    import re
    placed = {}
    for slack in (0, 2, 8):
        o, lg = asyncio.run(run(ttl=14400, slack=slack))
        last = [l for l in lg.splitlines() if "summary" in l][-1]
        gap = int(re.search(r"widest_gap=(\d+)", last).group(1))
        placed[slack] = (int(re.search(r"placed_by_prefix=(\d+)", last).group(1)), int(re.search(r"placed_by_balance=(\d+)", last).group(1)), gap)
        assert gap <= slack + 1, "slack %d: gap %d" % (slack, gap)
    print("slack -> (by prefix, refused for balance, widest gap):", placed)
    assert placed[0][0] < placed[2][0] < placed[8][0]
    print("SMOKE OK")
main()
