// musespark-pd-agentx-alisachen — AgentX replay of Muse Spark Open on sglang-torchtpu, prefill/decode
// disaggregated over Raiden on two tpu7x 2x2x1 hosts (8 chips): pod 0 runs the prefill engine and the mini-lb
// router, pod 1 the decode engine. Derived from muse-spark-agentx-singlehost-sglang-junyanxu (same weights,
// client and metrics) and from the stored JobSet of the dashboard point j-ec9464b2-4aaf-46fe-af8a.
//
// Server: benchmark/tpu/recipe/configs/muse_spark/agentic.py get_config(SERVER_CONCURRENCY, mode) of the staged
// tree, with per-role JSON overrides merged over server_args / runtime_env, so a tuning run changes no code:
//   PREFILL_ARGS / DECODE_ARGS      e.g. '{"prefill_decode_interval": 16}'
//   PREFILL_ENV / DECODE_ENV        e.g. '{"SGLANG_RAIDEN_PIPELINE_EARLY_PARTS": "1"}'
// The sglang tree comes from this VM with --map-dir "<tree>:sglang-server:/workspace/sglang".
//
//     cdk recipe render musespark-pd-agentx-alisachen CLIENT_CONCURRENCIES=32 SERVER_CONCURRENCY=32
//     cdk job create musespark-pd-agentx-alisachen -t agent-jobs,alisachen,ws3 \
//       --map-dir "/mnt/disks/scratch/alisachen/sglang-main:sglang-server:/workspace/sglang" \
//       CLIENT_CONCURRENCIES=32 SERVER_CONCURRENCY=32

local agentx = import 'cdk.agentx';
local cdk = import 'cdk.common';

// --- sglang-torchtpu source, staged with --map-dir -------------------------------
local codeMountPath = cdk.var('CODE_DIR', '/workspace/sglang');

// --- General & container images ---------------------------------------------
local jobName = cdk.var('JOB_NAME', 'musespark-pd-agentx-alisachen');
local serverImage = cdk.var('SERVER_IMAGE', 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:anvil-jax0112-97afaea9');
local clientImage = cdk.var('CLIENT_IMAGE', 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/inferencex-agentx:inferencex_bench_sep22');
local fetchImage = cdk.var('FETCH_IMAGE', 'google/cloud-sdk:slim');
local modelName = cdk.var('MODEL_NAME', 'meta-models/Muse-Spark-Open-816B-A42B-NVFP4');
local draftModelName = cdk.var('DRAFT_MODEL_NAME', 'RadixArk/Muse-Spark-Open-DFlash2');
local gcsCkptRoot = cdk.var('GCS_CKPT_ROOT', 'gs://cloud-devkit/ckpt/hf');
local modelRoot = '/models';

// --- Server config -------------------------------------------------------------
local serverConfigModule = cdk.var('SERVER_CONFIG_MODULE', 'benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_prefix_cache_kv_offload_dflash');
// JSON objects merged over the module's server_args / runtime_env, e.g. {"max_total_tokens":524288}.
local serverArgsOverrides = cdk.var('SERVER_ARGS_OVERRIDES', '{}');
// Per-role overrides, merged after the common ones.
local prefillArgs = cdk.var('PREFILL_ARGS', '{}');
local decodeArgs = cdk.var('DECODE_ARGS', '{}');
local prefillEnv = cdk.var('PREFILL_ENV', '{}');
local decodeEnv = cdk.var('DECODE_ENV', '{}');
// The concurrency key of agentic.py's patch table (running requests, interval, row cap) both engines use.
local serverConcurrency = cdk.numVar('SERVER_CONCURRENCY', 32);
// Optional tpu-sync wheel inside the staged tree, installed over the image's.
local tpuSyncWheel = cdk.var('TPU_SYNC_WHEEL', '');

// SGLANG_TPU_HOST_PADDING skips every speculative batch, so DFlash prefill pads on the device
// and compiles constant_pad_nd per chunk length; NO_D2H stages them on the experimental worker.
// The chunk-insert stride keeps per-chunk SWA tails out of the radix tree; without it a few
// long prompts fill the SWA pool and older prefixes are evicted whole.
local runtimeEnvOverrides = cdk.var('RUNTIME_ENV_OVERRIDES', '{"SGLANG_TPU_HOST_PADDING": null, "SGLANG_TPU_HOST_PADDING_NO_D2H": "1", "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": "131072"}');
// agentic.py drafts speculative_num_draft_tokens=8 per verify: 7 proposals plus the anchor.
local specDraftTokens = cdk.numVar('SPEC_DRAFT_TOKENS', 7);
// InferenceX replays Muse on the full (uncapped) trace with the model's 1M context; the 256k
// variant has ~5x shorter prompts and is not comparable to its GPU curves.
local contextLen = cdk.numVar('CONTEXT_LEN', 262144);
local traceLoader = cdk.var('TRACE_LOADER', 'semianalysis_cc_traces_weka_062126');

// --- TPU shape ---------------------------------------------------------------
local chips = cdk.numVar('TPU_CHIPS', 4);
local accelerator = cdk.var('TPU_ACCELERATOR_TYPE', 'tpu7x');
local topology = cdk.var('TPU_TOPOLOGY', '2x2x1');
local tensorParallelSize = 8;
local podIndexEnv = {};
local singleHostTpuEnv = {};
local nodeTopology = topology;
// EPHEMERAL_STORAGE=none drops the ephemeral-storage requests: on bodaborg-tpu7x-gsc that resource maps to a Kueue
// flavor without topology-aware scheduling, and a pod set asking for it is never admitted.
local dropEphemeral(r) =
  if cdk.var('EPHEMERAL_STORAGE', 'keep') == 'none'
  then { [k]: { [n]: r[k][n] for n in std.objectFields(r[k]) if n != 'ephemeral-storage' } for k in std.objectFields(r) }
  else r;
local routerPort = 8000;
// Scale-out: NUM_PREFILL prefill pods (indexes 0..P-1) and NUM_DECODE decode pods (P..P+D-1), one 4-chip host each;
// pod 0 also runs the mini-lb. The defaults keep the original two-pod layout and router. With more than one engine
// per role pass ROUTER_POLICY=session_hash ROUTER_SESSION_HEADER=X-Correlation-ID (a tree with
// agentx-offload-scaleout's router): every request of one conversation then reaches one prefill and one decode,
// which the radix sessions and the KV offload need, and the header becomes the body's session_id so that the
// engines' --session-id-header sessions see it (the mini-lb forwards bodies only).
local numPrefill = cdk.numVar('NUM_PREFILL', 1);
local numDecode = cdk.numVar('NUM_DECODE', 1);
// IDLE_PODS=<n>: extra server pods that hold their host and serve nothing, so an odd engine count fits whole
// 2-host slices (1P:2D is NUM_PREFILL=1 NUM_DECODE=2 IDLE_PODS=1: 16 chips held, 12 serving and reported).
local numIdle = cdk.numVar('IDLE_PODS', 0);
local numServerPods = numPrefill + numDecode + numIdle;
// Each child Job maps to a slice on GSC PHX. Preserve the two-host grouping
// by default. A four-host Job fits 1P:2D plus one idle pod on one 2x2x4.
local podsPerServerJob = cdk.numVar('SERVER_PODS_PER_JOB', std.min(2, numServerPods));
assert std.member([1, 2, 4], podsPerServerJob) && numServerPods > 0 &&
       numServerPods % podsPerServerJob == 0 : 'SERVER_PODS_PER_JOB must be 1, 2 or 4 and divide the server pod count';
local serverJobReplicas = numServerPods / podsPerServerJob;
local routerPolicy = cdk.var('ROUTER_POLICY', 'random');
local routerSessionHeader = cdk.var('ROUTER_SESSION_HEADER', '');
// ROUTER_KIND=gateway launches the image's own router (no mini-lb) with ROUTER_PREFILL_POLICY / ROUTER_DECODE_POLICY
// (random, round_robin, cache_aware, power_of_two, manual) and ROUTER_EXTRA (extra launch_router flags).
local routerKind = cdk.var('ROUTER_KIND', 'minilb');
local routerPrefillPolicy = cdk.var('ROUTER_PREFILL_POLICY', 'manual');
local routerDecodePolicy = cdk.var('ROUTER_DECODE_POLICY', 'power_of_two');
local routerExtra = cdk.var('ROUTER_EXTRA', '');
// ROUTER_KIND=stickyproxy: the routing of lkchen's 2P:3D GLM-5.3-Flash run j-e5b107d6-f378-4660-b5a3 (STICKY_ROUTER=true).
// One sub-router per prefill on 127.0.0.1:<18001+i>, each fronting that one prefill and ALL decodes, and on the router
// port a small aiohttp reverse proxy that pins every session (STICKY_HEADER, one value per conversation) to the
// sub-router, hence the prefill, with the fewest sessions whose last request started within STICKY_WINDOW_S (lowest
// index on a tie; a pin is kept for the life of the proxy; a request without the header goes round robin).
//   STICKY_SUBROUTER=gateway (theirs): the image's router with ROUTER_PREFILL_POLICY / ROUTER_DECODE_POLICY /
//     ROUTER_EXTRA; the decode is then that sub-router's decode policy (theirs: cache_aware; manual with the client's
//     X-SMG-Routing-Key keeps a session on one decode, assigned per sub-router).
//   STICKY_SUBROUTER=minilb: the mapped tree's mini-lb with ROUTER_POLICY / ROUTER_SESSION_HEADER; the decode is the
//     mini-lb's choice (random unless the tree hashes sessions: SGLANG_MINI_LB_SESSION_HASH_HEADER is exported as
//     STICKY_HEADER for the sub-routers, or pass ROUTER_POLICY=session_hash ROUTER_SESSION_HEADER=<header> on a tree
//     with that flag; both are a rendezvous hash over the decode URLs, the same in every sub-router).
// The proxy starts only once every engine answers /health and every sub-router is ready, and its own /health is 200
// only while every sub-router's is. It logs "[sticky-proxy] <utc> assign key=<session> prefill=<i> active=[...]" per
// new session and a "summary" line every STICKY_SUMMARY_S to router.log; sub-router output goes to router_sub<i>.log.
local stickyHeader = cdk.var('STICKY_HEADER', 'X-Correlation-ID');
local stickyWindowS = cdk.numVar('STICKY_WINDOW_S', 900);
local stickySummaryS = cdk.numVar('STICKY_SUMMARY_S', 60);
// The proxy's keep-alive towards the client, as SGLANG_TIMEOUT_KEEP_ALIVE on the engines.
local stickyKeepaliveS = cdk.numVar('STICKY_KEEPALIVE_S', 900);
// Placement of a new session (the proxy's comments say how each is used):
//   STICKY_AFFINITY_TTL_S          a session keeps its prefill until it has been silent this long
//   STICKY_PREFIX_BLOCK_CHARS      block size of the prompt-prefix fingerprints
//   STICKY_PREFIX_MIN_LEAD_BLOCKS  blocks by which one prefill must lead to attract a new session
//   STICKY_PREFIX_BALANCE_SLACK    the balance knob: a prefill may take a new session by prefix only while it
//                                  carries at most this many more active sessions than the lightest prefill
//                                  (0: never heavier than the lightest; larger: more cache hits, less balance)
local stickyAffinityTtlS = cdk.numVar('STICKY_AFFINITY_TTL_S', 14400);
local stickyPrefixBlockChars = cdk.numVar('STICKY_PREFIX_BLOCK_CHARS', 4096);
local stickyPrefixMinLead = cdk.numVar('STICKY_PREFIX_MIN_LEAD_BLOCKS', 1);
local stickyPrefixBalanceSlack = cdk.numVar('STICKY_PREFIX_BALANCE_SLACK', 4);
local stickySubrouter = cdk.var('STICKY_SUBROUTER', 'gateway');
assert routerKind != 'stickyproxy' || std.member(['gateway', 'minilb'], stickySubrouter) : 'STICKY_SUBROUTER is gateway or minilb';
local stickySubPort = 18001;
local stickyPromPort = 29001;
local stickyReadyTimeoutS = 300;
local enginePort = 30000;
local bootstrapPort = 8998;

// --- Benchmark client & replay --------------------------------------------------
local fastMode = cdk.boolVar('FAST', false);
local customDuration = cdk.rawVar('DURATION', '') != '';
local duration =
  if customDuration then cdk.numVar('DURATION')
  else if fastMode then 1200
  else 3600;
local concurrencies = agentx.parseConcurrencies(cdk.var('CLIENT_CONCURRENCIES', '1'));
local benchName = cdk.var('BENCH_NAME', 'musespark-pd-agentx-alisachen');
// CLIENT_ENV: a JSON object of extra environment for the bench container, e.g.
// {"AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID":"true"} (aiperf then sends X-Dynamo-Session-ID and, on
// sub-agent conversations, X-Dynamo-Parent-Session-ID; the mini-lb reads the latter under
// SGLANG_MINI_LB_SESSION_PARENT_HEADER).
local clientEnv = std.parseJson(cdk.var('CLIENT_ENV', '{}'));
// DEBUG_IDLE=true stages weights and /tmp/muse_config.json, then idles without a bench so
// servers can be relaunched in place (cdk_ssh); SGLANG_CACHE_DIR on the weight disk keeps
// compiled executables across relaunches.
local debugIdle = cdk.boolVar('DEBUG_IDLE', false);
// The engine's compile cache (SGLANG_CACHE_DIR) sits on the per-job weight disk, so every job compiles for about
// 38 minutes. COMPILE_CACHE_SAVE=true archives it to the job outputs as sglang-cache-<role>.tar.NNN once the engine
// answers /health: before the warm-up, so the copy never runs beside a timed phase (what compiles later is
// compiled again by the next job). COMPILE_CACHE_FROM=<job id> starts from that job's archives. The engine keys
// every entry on kernel sources, stack versions, compiler flags and device assignment
// (sglang_tpu/compile_cache.py), so an archive from another tree or image is at worst a miss; do not reuse one
// after editing a custom op outside the hashed sources.
local compileCacheSave = cdk.boolVar('COMPILE_CACHE_SAVE', false);
local compileCacheFrom = cdk.var('COMPILE_CACHE_FROM', '');
local outputsBucket = cdk.var('CDK_OUTPUTS_BUCKET', 'cloud-devkit');

local serverJobName = 'sglang-server';
local benchJobName = 'bench';

// ---------------------------------------------------------------------------
// The server
// ---------------------------------------------------------------------------

// 533 GB of NVFP4 weights plus the draft; the node boot disk cannot hold them.
local modelVolume = {
  name: 'model-storage',
  ephemeral: {
    volumeClaimTemplate: {
      spec: {
        storageClassName: cdk.var('MODEL_STORAGE_CLASS', 'premium-rwo'),
        accessModes: ['ReadWriteOnce'],
        resources: { requests: { storage: cdk.var('MODEL_STORAGE_SIZE', '1024Gi') } },
      },
    },
  },
};

// The server image has no gcloud.
local fetchScript = agentx.fill(
  |||
    set -euxo pipefail
    for repo in "@MODEL@" "@DRAFT@"; do
      mkdir -p "@ROOT@/${repo}"
      gcloud storage rsync -r "@GCS@/${repo}" "@ROOT@/${repo}"
      test -f "@ROOT@/${repo}/config.json"
    done
    du -sh "@ROOT@"/*/*
  ||| + (if compileCacheFrom == '' then '' else |||
    # The pod's index over the whole JobSet, as in the server script: with more than one child Job (1P:2D and up) the
    # completion index alone made pod 0 of the second Job, a decode, restore the prefill's archive and compile it all.
    _j=${HOSTNAME%-*}; _j=${_j##*-}; case "$_j" in ''|*[!0-9]*) _j=0;; esac
    idx=$(( _j * @SLICE@ + ${JOB_COMPLETION_INDEX:-${HOSTNAME##*-}} )); role=decode; if [ "$idx" -lt "@NP@" ]; then role=prefill; fi
    cache="@ROOT@/sglang-cache"; mkdir -p "$cache"
    # The archive is complete only once its .parts file is there; it holds the number of parts.
    mark=$(gcloud storage ls "gs://@BUCKET@/jobs/@FROM@/outputs/@FROM@-@SJOB@-0/*/@SJOB@/sglang-cache-${role}.parts" 2>/dev/null | head -1 || true)
    parts=""; if [ -n "$mark" ]; then parts=$(gcloud storage ls "${mark%.parts}.tar.*" 2>/dev/null | sort || true); fi
    if [ -n "$parts" ] && [ "$(echo "$parts" | wc -l)" = "$(gcloud storage cat "$mark" | tr -d '[:space:]')" ] \
        && gcloud storage cat $parts | tar -C "$cache" -xf -; then
      echo "compile cache of ${role} restored from @FROM@: $(du -sh "$cache" | cut -f1), $(find "$cache" -type f | wc -l) files"
    else
      rm -rf "$cache"; mkdir -p "$cache"
      echo "no usable compile cache for ${role} in @FROM@: compiling from scratch"
    fi
  |||),
  { MODEL: modelName, DRAFT: draftModelName, ROOT: modelRoot, GCS: gcsCkptRoot, FROM: compileCacheFrom,
    BUCKET: outputsBucket, SJOB: serverJobName, NP: numPrefill, SLICE: podsPerServerJob }
);

local fetchContainer = {
  name: 'fetch-weights',
  image: fetchImage,
  command: ['/bin/bash', '-c', fetchScript],
  env: [{ name: k } + podIndexEnv[k] for k in std.objectFields(podIndexEnv)],
  resources: { requests: { cpu: '16', memory: '32Gi' } },
  volumeMounts: [agentx.mount('model-storage', modelRoot)],
};

// The proxy of ROUTER_KIND=stickyproxy (aiohttp, which the server image has for the mini-lb). Bodies with a
// Content-Length are passed through as they arrive, answers are relayed chunk by chunk. No at-signs in here: fill().
local stickyProxyPy =
  |||
    import asyncio, hashlib, json, os, sys, time
    import aiohttp
    from aiohttp import web

    PORT = int(sys.argv[1])
    BACKENDS = sys.argv[2:]
    N = len(BACKENDS)
    HEADER = os.environ["STICKY_HEADER"]
    WINDOW_S = float(os.environ["STICKY_WINDOW_S"])
    SUMMARY_S = float(os.environ["STICKY_SUMMARY_S"])
    KEEPALIVE_S = float(os.environ["STICKY_KEEPALIVE_S"])
    HEALTH_PATH = os.environ.get("STICKY_HEALTH_PATH") or "/health"
    HEALTH_TIMEOUT_S = float(os.environ.get("STICKY_HEALTH_TIMEOUT_S") or 30)
    # A session stays on its sub-router until it has been silent this long (its prefill holds its prefix).
    AFFINITY_TTL_S = float(os.environ["STICKY_AFFINITY_TTL_S"])
    # Placement of a new session by prompt prefix: the prompt text is cut into blocks of this many characters and
    # each leading run of whole blocks gets a fingerprint. A new session goes to the sub-router that has served the
    # longest run of its prompt (a sub-agent or a fork lands where its parent's prefix is cached), unless that
    # sub-router does not lead by MIN_LEAD blocks or already carries BALANCE_SLACK more active sessions than the
    # lightest one; then the lightest one takes it.
    PREFIX_BLOCK_CHARS = int(os.environ["STICKY_PREFIX_BLOCK_CHARS"])
    PREFIX_MAX_BLOCKS = int(os.environ.get("STICKY_PREFIX_MAX_BLOCKS") or 64)
    PREFIX_MIN_LEAD = int(os.environ["STICKY_PREFIX_MIN_LEAD_BLOCKS"])
    PREFIX_BALANCE_SLACK = int(os.environ["STICKY_PREFIX_BALANCE_SLACK"])
    # session key -> sub-router index, and the start time of its last request
    assign, last = {}, {}
    # prefix fingerprint -> {sub-router index: time it was last served there}
    seen = {}
    by_prefix, by_load, by_balance, expired = [0], [0], [0], [0]
    # Largest gap between the heaviest and the lightest sub-router's active sessions seen at a placement.
    widest = [0]
    rr = [0]
    sessions, requests, inflight, errors, gone = [0] * N, [0] * N, [0] * N, [0] * N, [0] * N
    nokey = [0]
    HOP = ("host", "content-length", "transfer-encoding", "connection", "content-encoding")


    def log(msg):
        now = time.time()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + ".%03dZ" % int(now % 1 * 1000)
        print("[sticky-proxy] " + stamp + " " + msg, flush=True)


    def active_counts(now):
        counts = [0] * N
        for k, v in assign.items():
            if now - last[k] < WINDOW_S:
                counts[v] += 1
        return counts


    def prompt_text(body):
        # The text whose prefix the prefill caches: the messages in order (or the prompt), else the raw body.
        try:
            doc = json.loads(body)
        except ValueError:
            return body.decode("utf-8", "replace")
        if not isinstance(doc, dict):
            return body.decode("utf-8", "replace")
        messages = doc.get("messages")
        if isinstance(messages, list):
            parts = []
            for m in messages:
                if isinstance(m, dict):
                    content = m.get("content")
                    parts.append(str(m.get("role")))
                    parts.append(content if isinstance(content, str) else json.dumps(content, sort_keys=True))
                else:
                    parts.append(json.dumps(m, sort_keys=True))
            return "\n".join(parts)
        prompt = doc.get("prompt")
        return prompt if isinstance(prompt, str) else json.dumps(prompt, sort_keys=True)


    def prefix_chain(body):
        # One fingerprint per leading run of whole blocks: chain[i] covers blocks 0..i.
        text = prompt_text(body)
        h = hashlib.blake2b(digest_size=8)
        chain = []
        for i in range(min(len(text) // PREFIX_BLOCK_CHARS, PREFIX_MAX_BLOCKS)):
            h.update(text[i * PREFIX_BLOCK_CHARS : (i + 1) * PREFIX_BLOCK_CHARS].encode("utf-8", "replace"))
            chain.append(h.digest())
        return chain


    def prefix_depths(chain, now):
        # For each sub-router, how many leading blocks of this prompt it has served within the affinity time.
        depths = [0] * N
        for b in range(N):
            for fp in chain:
                t = seen.get(fp, {}).get(b)
                if t is None or now - t >= AFFINITY_TTL_S:
                    break
                depths[b] += 1
        return depths


    def pick(key, chain):
        now = time.time()
        b = assign.get(key)
        if b is not None and now - last[key] >= AFFINITY_TTL_S:
            expired[0] += 1
            b = None
        if b is None:
            # No await between the counts and the pin, so a burst of new sessions is placed one by one.
            counts = active_counts(now)
            depths = prefix_depths(chain, now)
            lightest = counts.index(min(counts))
            deepest = depths.index(max(depths))
            lead = depths[deepest] - max([d for i, d in enumerate(depths) if i != deepest] or [0])
            # A sub-router that has never been given a session holds nothing to compare with: it takes the next
            # new session, so the text every conversation starts with ends up on all of them and stops counting.
            cold = min(sessions) == 0
            if not cold and lead >= PREFIX_MIN_LEAD and counts[deepest] - counts[lightest] <= PREFIX_BALANCE_SLACK:
                b, why = deepest, "prefix"
                by_prefix[0] += 1
            elif not cold and lead >= PREFIX_MIN_LEAD:
                # Its prefix is on a sub-router that is already too far ahead: balance wins, the lightest takes it.
                b, why = lightest, "balance"
                by_balance[0] += 1
            else:
                # The sub-router with the fewest sessions active in the window (lowest index on a tie).
                b, why = lightest, "load"
                by_load[0] += 1
            counts[b] += 1
            widest[0] = max(widest[0], max(counts) - min(counts))
            assign[key] = b
            sessions[b] += 1
            log("assign key=%s prefill=%d by=%s depths=%s active=%s" % (key, b, why, depths, counts))
        last[key] = now
        for fp in chain:
            seen.setdefault(fp, {})[b] = now
        return b


    def forget(now):
        # Drop sessions and fingerprints that have been silent for the affinity time.
        for k in [k for k, t in last.items() if now - t >= AFFINITY_TTL_S]:
            del last[k], assign[k]
        for fp in [fp for fp, m in seen.items() if all(now - t >= AFFINITY_TTL_S for t in m.values())]:
            del seen[fp]


    async def probe(session, backend):
        try:
            timeout = aiohttp.ClientTimeout(total=HEALTH_TIMEOUT_S)
            async with session.get(backend + HEALTH_PATH, timeout=timeout) as r:
                await r.read()
                return r.status
        except Exception as e:
            return repr(e)


    async def health(req):
        # 200 only while every sub-router answers 200 on its own health path.
        results = await asyncio.gather(*(probe(req.app["session"], b) for b in BACKENDS))
        bad = [dict(backend=b, status=s) for b, s in zip(BACKENDS, results) if s != 200]
        if bad:
            return web.json_response(dict(unhealthy=bad), status=503)
        return web.json_response(dict(status="ok", backends=N))


    async def handle(req):
        key = req.headers.get(HEADER)
        body = None
        if key is None:
            rr[0] += 1
            nokey[0] += 1
            b = rr[0] % N
        else:
            # A session's request is read whole: its prompt prefix decides where a new session goes and is
            # remembered for the sessions that come after it.
            body = (await req.read()) if req.body_exists else b""
            b = pick(key, prefix_chain(body) if body else [])
        requests[b] += 1
        inflight[b] += 1
        headers = dict((k, v) for k, v in req.headers.items() if k.lower() not in HOP)
        if body is not None:
            data = body or None
        elif not req.body_exists:
            data = None
        elif "Content-Length" in req.headers and "Content-Encoding" not in req.headers:
            # The body is passed through as it arrives, under the client's own Content-Length.
            data = req.content
            headers["Content-Length"] = req.headers["Content-Length"]
        else:
            data = await req.read() or None
        resp = None
        try:
            async with req.app["session"].request(
                req.method, BACKENDS[b] + req.path_qs, data=data, headers=headers, allow_redirects=False
            ) as r:
                resp = web.StreamResponse(
                    status=r.status,
                    headers=dict((k, v) for k, v in r.headers.items() if k.lower() not in HOP),
                )
                try:
                    await resp.prepare(req)
                    async for chunk in r.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                except ConnectionError:
                    # The client went away; leaving the block closes the upstream request too.
                    gone[b] += 1
                return resp
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            errors[b] += 1
            log("error key=%s prefill=%d path=%s %r" % (key, b, req.path, e))
            if resp is None or not resp.prepared:
                return web.Response(status=502, text="sticky proxy: sub-router %d: %r" % (b, e))
            # Mid-stream: drop the connection so the client sees a broken stream, not a clean end.
            raise
        finally:
            inflight[b] -= 1


    def summary():
        log(
            "summary window_s=%g active=%s sessions=%s requests=%s inflight=%s errors=%s client_gone=%s nokey=%d "
            "placed_by_prefix=%d placed_by_balance=%d placed_by_load=%d balance_slack=%d widest_gap=%d "
            "affinity_expired=%d fingerprints=%d"
            % (WINDOW_S, active_counts(time.time()), sessions, requests, inflight, errors, gone, nokey[0],
               by_prefix[0], by_balance[0], by_load[0], PREFIX_BALANCE_SLACK, widest[0], expired[0], len(seen))
        )


    async def summarize(app):
        while True:
            await asyncio.sleep(SUMMARY_S)
            forget(time.time())
            summary()


    async def on_startup(app):
        app["session"] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None),
            connector=aiohttp.TCPConnector(limit=0),
        )
        app["summary"] = asyncio.ensure_future(summarize(app))
        log(
            "listening port=%d header=%s window_s=%g affinity_ttl_s=%g prefix_block_chars=%d health=%s backends=%s"
            % (PORT, HEADER, WINDOW_S, AFFINITY_TTL_S, PREFIX_BLOCK_CHARS, HEALTH_PATH, " ".join(BACKENDS))
        )


    async def on_cleanup(app):
        app["summary"].cancel()
        summary()
        await app["session"].close()


    def make_app():
        app = web.Application(client_max_size=1 << 31)
        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)
        app.router.add_get("/health", health)
        app.router.add_route("*", "/{tail:.*}", handle)
        return app


    web.run_app(make_app(), host="0.0.0.0", port=PORT, access_log=None, keepalive_timeout=KEEPALIVE_S, print=None)
  |||;
// The launcher of ROUTER_KIND=stickyproxy, placed in both server scripts (text at column 0: it carries a heredoc).
// It reads the script's ROUTER_ARGS and runs in the background like the other routers.
local stickyRouterFn = if routerKind != 'stickyproxy' then '# (the sticky proxy launcher is rendered with ROUTER_KIND=stickyproxy)' else agentx.fill(
  |||
    # ROUTER_KIND=stickyproxy: one sub-router per prefill (all decodes each) behind a session-pinning proxy.
    sticky_router_start() {
    cat > /tmp/sticky_proxy.py <<'STICKYPY'
    @PY@STICKYPY
    (
      set +x
      out="${CDK_OUTPUT_DIR:-/tmp}"; mkdir -p "$out" || true
      kind="${STICKY_SUBROUTER:?}"
      PFU=(); PFB=(); DEC=(); DURL=(); REST=()
      set -- "${ROUTER_ARGS[@]}"
      while [ $# -gt 0 ]; do
        case "$1" in
          --prefill) PFU+=("$2"); PFB+=("$3"); shift 3;;
          --decode) DEC+=(--decode "$2"); DURL+=("$2"); shift 2;;
          *) REST+=("$1"); shift;;
        esac
      done
      # No sub-router before every engine answers: the gateway gives up registering workers after a few minutes.
      for u in "${PFU[@]}" "${DURL[@]}"; do
        until curl -sf -m 5 "$u/health" > /dev/null; do sleep 10; done
      done
      BACKENDS=()
      for i in "${!PFU[@]}"; do
        port=$((@SPORT@ + i))
        if [ "$kind" = "gateway" ]; then
          # The image's installed router, as in ROUTER_KIND=gateway (the mapped tree's sources carry no compiled gateway).
          # shellcheck disable=SC2086
          PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | tr ':' '\n' | grep -v 'sgl-model-gateway' | paste -sd: -)" \
          python3 -m sglang_router.launch_router --pd-disaggregation \
            --prefill-policy "${ROUTER_PREFILL_POLICY:?}" --decode-policy "${ROUTER_DECODE_POLICY:?}" \
            $(printf '%s' "${ROUTER_EXTRA:-}" | tr ',' ' ') \
            --prefill "${PFU[$i]}" "${PFB[$i]}" "${DEC[@]}" \
            --host 127.0.0.1 --port "$port" --prometheus-port "$((@PPORT@ + i))"
        else
          SGLANG_MINI_LB_SESSION_HASH_HEADER="${SGLANG_MINI_LB_SESSION_HASH_HEADER:-${STICKY_HEADER:?}}" \
          python3 -m sglang_router.launch_router --pd-disaggregation --mini-lb \
            --mini-lb-policy "${ROUTER_POLICY:?}" \
            --prefill "${PFU[$i]}" "${PFB[$i]}" "${DEC[@]}" "${REST[@]}" \
            --host 127.0.0.1 --port "$port"
        fi 2>&1 | sed -u "s/^/[sub-router $i] /" | tee -a "$out/router_sub$i.log" \
          | grep --line-buffered -v "finished processing request" >&3 &
        BACKENDS+=("http://127.0.0.1:$port")
      done
      # The gateway's /health is 200 with no worker registered; its /readiness needs healthy workers.
      hp=/health; if [ "$kind" = "gateway" ]; then hp=/readiness; fi
      for b in "${BACKENDS[@]}"; do
        t0=$SECONDS
        until [ "$(curl -s -o /dev/null -m 30 -w '%{http_code}' "$b$hp")" = "200" ]; do
          if (( SECONDS - t0 > @READY@ )); then
            if [ "$hp" != /health ] && [ "$(curl -s -o /dev/null -m 30 -w '%{http_code}' "$b/health")" = "200" ]; then
              echo "[sticky-proxy] WARN: $b$hp not 200 after @READY@s but /health is; gating on /health"
              hp=/health; break
            fi
            echo "[sticky-proxy] ERROR: sub-router $b not ready after @READY@s; the proxy is not started"
            exit 1
          fi
          sleep 2
        done
      done
      echo "[sticky-proxy] starting on :@RPORT@ over ${BACKENDS[*]} (sub-router=$kind health=$hp)"
      STICKY_HEALTH_PATH="$hp" exec python3 -u /tmp/sticky_proxy.py @RPORT@ "${BACKENDS[@]}"
    ) 3>&1 > >(tee -a "${CDK_OUTPUT_DIR:-/tmp}/router.log") 2>&1 &
    }
  |||,
  { PY: stickyProxyPy, RPORT: routerPort, SPORT: stickySubPort, PPORT: stickyPromPort, READY: stickyReadyTimeoutS }
);

local serverScript = agentx.fill(
  |||
    set -x
    test -d "@CODE@/sglang_tpu" || { echo "no sglang tree at @CODE@ (pass --map-dir <tree>:sglang-server:@CODE@)"; exit 1; }
    cat "@CODE@/.sglang_rev" 2>/dev/null || git -C "@CODE@" log -1 --oneline || true
    cd "@CODE@"
    pip install --no-deps --no-build-isolation -e "@CODE@" || exit 1
    SGLANG_BUILD_RUST_EXTS=none pip install --no-deps --no-build-isolation -e "@CODE@/python" || exit 1
    python3 -c "import zstandard" 2>/dev/null || pip install -q zstandard || exit 1
    if [ -n "${TPU_SYNC_WHEEL:-}" ]; then pip install --no-deps "@CODE@/$TPU_SYNC_WHEEL" || exit 1; fi
    if [ -n "${TPU_SYNC_VERSION:-}" ]; then pip install -q --no-deps --pre "tpu-sync-torch==$TPU_SYNC_VERSION" || exit 1; fi
    # tpu-sync >= dev20261029's torch extension links libibverbs.so.1, which this image lacks.
    if ! ldconfig -p | grep -q 'libibverbs.so.1'; then
      (apt-get update -qq && apt-get install -y -qq --no-install-recommends libibverbs1) > /tmp/apt.log 2>&1 || { tail -5 /tmp/apt.log; echo "FAIL: apt-get libibverbs1"; exit 1; }
    fi
    export PYTHONPATH="@CODE@/sgl-model-gateway/bindings/python/src:@CODE@/python${PYTHONPATH:+:$PYTHONPATH}"
    python3 -c "import sglang_tpu,sys; sys.exit(0 if sglang_tpu.__file__.startswith('@CODE@') else 1)" \
      || { echo "sglang_tpu resolved outside the staged tree"; exit 1; }
    rm -f /tmp/libtpu* /dev/shm/libtpu* 2>/dev/null || true

    if [ "${JOB_COMPLETION_INDEX:?}" -lt "${NUM_PREFILL:?}" ]; then ROLE=prefill; else ROLE=decode; fi
    export ROLE
    export MUSE_SPARK_MODEL="$MODEL_ROOT/$MODEL_NAME" MUSE_SPARK_DRAFT_MODEL="$MODEL_ROOT/$DRAFT_MODEL_NAME"
    python3 - > /tmp/muse_config.json <<'PY' || exit 1
    import importlib, json, os

    # The maintained P/D config on main (the nightly PP8 prefill + TP8 decode pair). agentic.get_config's
    # prefill/decode modes do not pass main's own argument validation (j-de37ff1a-9c08-446c-9cea).
    module = importlib.import_module(os.environ["SERVER_CONFIG_MODULE"])
    role = os.environ["ROLE"]
    cfg = json.loads(json.dumps(module.PREFILL_CONFIG if role == "prefill" else module.DECODE_CONFIG))
    args = cfg["server_args"]
    args["port"] = int(os.environ["ENGINE_PORT"])
    if role == "prefill":
        args["disaggregation_bootstrap_port"] = int(os.environ["BOOTSTRAP_PORT"])
    # AgentX serving shape over the nightly probe shape: long context, no 8K token cap, the dashboard
    # point's window share, one running slot per client.
    args["context_length"] = int(os.environ["CONTEXT_LEN"])
    args["max_running_requests"] = int(os.environ["SERVER_CONCURRENCY"])
    args["max_total_tokens"] = None
    args["swa_full_tokens_ratio"] = 0.0625
    args.update(json.loads(os.environ["SERVER_ARGS_OVERRIDES"]))
    args.update(json.loads(os.environ["PREFILL_ARGS" if role == "prefill" else "DECODE_ARGS"]))
    # A null override removes the argument.
    for key in [k for k, v in args.items() if v is None]:
        del args[key]
    env = cfg["runtime_env"]
    # One engine on this host; the router is started below.
    for key in ("LB_PORT", "HEALTH_TIMEOUT", "FORCE_SINGLE_HOST"):
        env.pop(key, None)
    env["SGLANG_LAUNCHER_RANK"] = "0"
    env.update(json.loads(os.environ["RUNTIME_ENV_OVERRIDES"]))
    env.update(json.loads(os.environ["PREFILL_ENV" if role == "prefill" else "DECODE_ENV"]))
    cfg["group"] = {"hosts": 1}
    print(json.dumps(cfg, indent=1))
    PY
    cat /tmp/muse_config.json
    if [ "${DEBUG_IDLE:-0}" = "1" ]; then
      echo "DEBUG_IDLE: config staged at /tmp/muse_config.json; idling"
      exec sleep infinity
    fi
    if [ "${JOB_COMPLETION_INDEX:?}" = 0 ]; then
      ROUTER_ARGS=()
      for i in $(seq 0 $((NUM_PREFILL - 1))); do
        ROUTER_ARGS+=(--prefill "http://${JS_NAME}-@JOB@-0-${i}.${JS_NAME}:@EPORT@" @BPORT@)
      done
      for i in $(seq "$NUM_PREFILL" $((NUM_PREFILL + NUM_DECODE - 1))); do
        ROUTER_ARGS+=(--decode "http://${JS_NAME}-@JOB@-0-${i}.${JS_NAME}:@EPORT@")
      done
      if [ -n "${ROUTER_SESSION_HEADER:-}" ]; then ROUTER_ARGS+=(--mini-lb-session-header "$ROUTER_SESSION_HEADER"); fi
      @STICKY_FN@
      if [ "${ROUTER_KIND:-minilb}" = "gateway" ]; then
        # The router as the image ships it (SGLang Model Gateway, no mini-lb): sticky routing on the client's
        # X-SMG-Routing-Key with --prefill-policy manual, or prefix matching with cache_aware.
        # shellcheck disable=SC2086
        # The mapped tree's router sources shadow the installed package and carry no compiled gateway: run the
        # installed one (drop the tree's bindings from PYTHONPATH for this process only).
        # The gateway answers /health with no workers registered and gives up registering after a few minutes,
        # so it is started only once every engine answers (the bench waits for the router's port).
        (
          for u in "${ROUTER_ARGS[@]}"; do
            case "$u" in http*) until curl -sf -m 5 "$u/health" > /dev/null; do sleep 10; done;; esac
          done
          PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | tr ':' '\n' | grep -v 'sgl-model-gateway' | paste -sd: -)" \
          exec python3 -m sglang_router.launch_router --pd-disaggregation \
            --prefill-policy "${ROUTER_PREFILL_POLICY:?}" --decode-policy "${ROUTER_DECODE_POLICY:?}" \
            $(printf '%s' "${ROUTER_EXTRA:-}" | tr ',' ' ') "${ROUTER_ARGS[@]}" \
            --host 0.0.0.0 --port @RPORT@
        ) > >(tee -a "${CDK_OUTPUT_DIR:-/tmp}/router.log") 2>&1 &
      elif [ "${ROUTER_KIND:-minilb}" = "stickyproxy" ]; then
        sticky_router_start
      else
      python3 -m sglang_router.launch_router --pd-disaggregation --mini-lb \
        --mini-lb-policy "${ROUTER_POLICY:?}" "${ROUTER_ARGS[@]}" \
        --host 0.0.0.0 --port @RPORT@ > >(tee -a "${CDK_OUTPUT_DIR:-/tmp}/router.log") 2>&1 &
      fi
      # Engine metrics once a minute into the job outputs: read-only GETs of each engine's /metrics, kept to the
      # scheduler stage clock, the queue and pool gauges and the token counters. ENGINE_METRICS_S=0 turns it off.
      if [ -n "${CDK_OUTPUT_DIR:-}" ] && [ "${ENGINE_METRICS_S:-60}" != "0" ]; then
        (
          set +x
          mkdir -p "$CDK_OUTPUT_DIR"
          KEEP='^sglang:(scheduler_(stage|idle|process_cpu)_seconds_total|scheduler_iterations_total|forward_execution_seconds_total|num_(running|queue)_reqs|num_decode_(prealloc|transfer)_queue_reqs|num_prefill_(inflight|bootstrap)_queue_reqs|(kv|window)_(used|available|evictable)_tokens|hicache_host_used_tokens|(prompt|cached|generation|evicted|load_back|backuped|hicache_backup|prefill_effective|realtime)_tokens_total|num_requests_total|spec_verify_calls_total|num_retracted_requests_total|kv_transfer_oldest_inflight_age_seconds|(eviction_duration_seconds|load_back_duration_seconds|hicache_backup_duration_seconds|queue_time_seconds|kv_transfer_latency_ms|kv_transfer_alloc_ms|kv_transfer_total_mb|kv_transfer_speed_gb_s)_(sum|count))[ {]'
          while :; do
            ts=$(date +%s); r=prefill; n=0
            for u in "${ROUTER_ARGS[@]}"; do
              case "$u" in
                --prefill) r=prefill ;;
                --decode) r=decode ;;
                http*) { curl -sf -m 8 "$u/metrics" 2>/dev/null | grep -E "$KEEP" | sed "s|^|$ts $r$n |" >> /tmp/engine_metrics.txt; } || true; n=$((n + 1)) ;;
              esac
            done
            { gzip -c /tmp/engine_metrics.txt > /tmp/engine_metrics.txt.gz && cp /tmp/engine_metrics.txt.gz "$CDK_OUTPUT_DIR/engine_metrics.txt.gz"; } 2>/dev/null || true
            sleep "${ENGINE_METRICS_S:-60}"
          done
        ) &
      fi
    fi
    echo "trace-start-event: name=sglang-$ROLE ts=$(date +'%s.%N') pid=sglang tid=sglang"
    if grep -qE 'MUSE_DIAG_LOG[\\]*":[ ]*[\\]*"1' /tmp/muse_config.json && [ -n "${CDK_OUTPUT_DIR:-}" ]; then
      # Diagnostic runs: the device launch log and the scheduler's diagnostic lines, complete, kept on local
      # disk and copied to the job outputs every 4 minutes (the archived server log keeps only its tail).
      DIAG=/tmp/diag-$ROLE.txt
      mkdir -p "$CDK_OUTPUT_DIR"
      # Also the size of the compile cache (MB, files), to judge whether keeping it across jobs is practical.
      diag_copy() {
        { echo "$(date -u +%H:%M:%S) $(du -sm "$SGLANG_CACHE_DIR" 2>/dev/null | cut -f1) MB $(find "$SGLANG_CACHE_DIR" -type f 2>/dev/null | wc -l) files" >> "$CDK_OUTPUT_DIR/sglang-cache-size-$ROLE.txt"; } 2>/dev/null || true
        gzip -c "$DIAG" > "/tmp/diag-$ROLE.txt.gz" 2>/dev/null && cp "/tmp/diag-$ROLE.txt.gz" "$CDK_OUTPUT_DIR/diag-$ROLE.txt.gz"
      }
      ( while :; do sleep 240; diag_copy; done ) &
      if [ "${COMPILE_CACHE_SAVE:-0}" = 1 ]; then
        # In 1 GB parts: the output directory is a gcsfuse mount, which holds a file on the node's disk until it
        # is closed. Files of the last minute are left out: one may still be written by a compile of the warm-up.
        ( set -o pipefail
          until curl -sf -m 5 "http://localhost:$ENGINE_PORT/health" > /dev/null; do sleep 10; done
          t0=$(date +%s); out="$CDK_OUTPUT_DIR/sglang-cache-$ROLE"
          if ( cd "$SGLANG_CACHE_DIR" && find . -type f -mmin +1 -print0 | tar --null -T - -cf - ) | split -b 1024m -d -a 3 - "$out.tar."; then
            ls "$out.tar."* | wc -l > "$out.parts"
            echo "compile cache saved: $(cat "$out.parts") parts, $(du -smc "$out.tar."* | tail -1 | cut -f1) MB, $(( $(date +%s) - t0 )) s"
          else
            echo "compile cache not saved"; rm -f "$out.tar."* "$out.parts"
          fi ) &
      fi
      trap diag_copy TERM EXIT
      python3 -m benchmark.tpu.launch_server --config @/tmp/muse_config.json 2>&1 \
        | tee >(grep --line-buffered -aE 'dflash draft parity|spec compile policy|Fatal Python error|Current thread|Thread 0x|Segfault|SIGSEGV|SIGABRT|terminate called|unknown>|Executables|SCHEDITER|SCHEDSTAGE|ROUTEHIST|PPTICK|PPBOOT|PPFORM |prefill_hol_bypass:|PP prefill row released|PP load-ahead|Decode batch|Prefill batch|KV free fence|copy-ahead|Blocking on a KV backup|Recompute diag|Load-back wait diag|Window host eviction diag|Prefill defer diag|is not supported on this|dram-offload|SWA drop diag|SWA sync backup diag|Cache wait diag|SWA host eviction|Detailed error|UserFatal|halted|RuntimeError|Traceback|Scheduler hit an exception|Spec step diag|PD admit drain|File ./workspace|Error: |core location|megakernel built|data plane NIC|InitTransportServer|RaidenKVManager|Raiden KV transfer ready|raiden-landing|raiden-cut|pool size|max_total_num_tokens|host pool' > "$DIAG")
      SERVER_EXIT_CODE=${PIPESTATUS[0]}
      diag_copy
    else
      python3 -m benchmark.tpu.launch_server --config @/tmp/muse_config.json
      SERVER_EXIT_CODE=$?
    fi
    echo "trace-end-event: name=sglang-$ROLE ts=$(date +'%s.%N') pid=sglang tid=sglang"
    exit ${SERVER_EXIT_CODE}
  |||,
  { CODE: codeMountPath, JOB: serverJobName, EPORT: enginePort, BPORT: bootstrapPort, RPORT: routerPort, STICKY_FN: stickyRouterFn }
);

// OWNER_LAUNCHER=true serves the way the dashboard point j-ec9464b2-4aaf-46fe-af8a did: the owner's tree from
// its NFS export (pass --mount-nfs "<ip>:<path>:sglang-server:/nfs-src"), installed and started with that tree's own
// benchmark/tpu/recipe/muse_spark_agentx_launcher.sh <role> <concurrency>. The tree is copied into the container
// first, so nothing is written to the owner's directory. Use that job's image and tpu-sync wheel
// (SERVER_IMAGE, TPU_SYNC_WHEEL empty, TPU_SYNC_VERSION=none).
local ownerLauncher = cdk.boolVar('OWNER_LAUNCHER', false);
// SANITY_PROMPTS=true: before each replay the bench sends three fixed prompts at temperature 0 and prints the
// answers as SANITY_OUT lines, so two server builds can be compared on real weights from the bench log.
local sanityPrompts = cdk.boolVar('SANITY_PROMPTS', false);
// KV_VALIDATE=true: before the replay the bench sends KVVAL_PROMPTS (default 24) long fixed prompts one at a
// time at temperature 0, twice. With a prefill pool smaller than one round (PREFILL_ARGS max_total_tokens) the
// second round's prefixes come back from host, so its answers test the KV that was backed up and loaded back
// against the first round's fresh compute. Prints KVVAL lines and a KVVAL_SUMMARY in the bench log. Needs real
// acceptance on the decode (SGLANG_SIMULATE_ACC_LEN=-1).
local kvValidate = cdk.boolVar('KV_VALIDATE', false);
// KV_VALIDATE_ONLY=true (with KV_VALIDATE=true): stop after the KVVAL rounds, no AgentX replay. The fast accuracy
// check of a KV cache change: CLIENT_ENV sets KVVAL_PAIRS (about 5.83 tokens a pair: 21900 for 128K-token
// prompts, 43800 for 256K), KVVAL_PROMPTS and KVVAL_MAX_TOKENS; cap the prefill pool (PREFILL_ARGS
// max_total_tokens) below one round so round 2 is served from host. The job ends as failed (no result file);
// the KVVAL lines are in the bench log.
local kvValidateOnly = cdk.boolVar('KV_VALIDATE_ONLY', false);
local ownerServerScript = agentx.fill(
  |||
    set -x
    # The global index is the child Job index from the hostname times its
    # parallelism plus the local completion index. See the router URLs below.
    _h=$(hostname); _j=${_h%-*}; _j=${_j##*-}; case "$_j" in ''|*[!0-9]*) _j=0;; esac
    GIDX=$(( _j * @SLICE@ + ${JOB_COMPLETION_INDEX:?} ))
    if [ "${GIDX:?}" -ge "$(( ${NUM_PREFILL:?} + ${NUM_DECODE:?} ))" ]; then
      echo "IDLE_PODS: pod index $GIDX serves nothing"; exec sleep infinity
    fi
    # DECODE_CODE=<path>: the decode pods serve another tree, staged with a second --map-dir at that path.
    if [ -n "${DECODE_CODE:-}" ] && [ "${GIDX:?}" -ge "${NUM_PREFILL:?}" ]; then
      test -d "$DECODE_CODE/sglang_tpu" || { echo "no decode tree at $DECODE_CODE"; exit 1; }
      find "@CODE@" -mindepth 1 -delete && cp -a "$DECODE_CODE"/. "@CODE@"/ || { echo "FAIL: copy of the decode tree"; exit 1; }
    fi
    # The tree is either staged with --map-dir at @CODE@ or copied from an NFS export mounted at /nfs-src.
    if [ -d /nfs-src/sglang_tpu ]; then
      mkdir -p "@CODE@" && cp -a /nfs-src/. "@CODE@/" || { echo "FAIL: copy of the NFS tree"; exit 1; }
    fi
    test -d "@CODE@/sglang_tpu" || { echo "no tree at @CODE@ (pass --map-dir <tree>:sglang-server:@CODE@ or --mount-nfs ...:/nfs-src)"; exit 1; }
    cat "@CODE@/.sglang_rev" 2>/dev/null || true
    git -C "@CODE@" log -1 --oneline || true
    git -C "@CODE@" status --short | head -40 || true
    cd "@CODE@"
    pip install --no-deps --no-build-isolation -e "@CODE@" || exit 1
    SGLANG_BUILD_RUST_EXTS=none pip install --no-deps --no-build-isolation -e "@CODE@/python" || exit 1
    if [ -n "${TPU_SYNC_WHEEL:-}" ]; then pip install --no-deps "@CODE@/$TPU_SYNC_WHEEL" || exit 1; fi
    if [ -n "${TPU_SYNC_VERSION:-}" ]; then pip install -q --no-deps --pre "tpu-sync-torch==$TPU_SYNC_VERSION" || exit 1; fi
    pip list 2>/dev/null | grep -iE '^(torch|torch[-_]tpu|tpu[-_]sync[-_]torch|libtpu|jax) '
    export PYTHONPATH="@CODE@/sgl-model-gateway/bindings/python/src:@CODE@/python${PYTHONPATH:+:$PYTHONPATH}"
    rm -f /tmp/libtpu* /dev/shm/libtpu* 2>/dev/null || true
    # PREFILL_ENV / DECODE_ENV (JSON objects) are exported for this pod's role; the launcher's children inherit them.
    ROLE_ENV_JSON="${DECODE_ENV:-}"; if [ "${GIDX:?}" -lt "${NUM_PREFILL:?}" ]; then ROLE_ENV_JSON="${PREFILL_ENV:-}"; fi
    eval "$(ROLE_ENV_JSON="$ROLE_ENV_JSON" python3 -c 'import json,os,shlex; [print("export %s=%s" % (k, shlex.quote(str(v)))) for k,v in json.loads(os.environ.get("ROLE_ENV_JSON") or "{}").items()]')"
    env | grep -E "^(SGLANG_(ENABLE_PREFILL_KV|PD_OFFLOAD)|TPU_RAIDEN_.*TIMEOUT)" | sort || true
    LAUNCHER="@CODE@/benchmark/tpu/recipe/muse_spark_agentx_launcher.sh"
    if [ "${GIDX:?}" = 0 ]; then
      ROUTER_ARGS=()
      for i in $(seq 0 $((NUM_PREFILL - 1))); do
        ROUTER_ARGS+=(--prefill "http://${JS_NAME}-@JOB@-$((i / @SLICE@))-$((i % @SLICE@)).${JS_NAME}:@EPORT@" @BPORT@)
      done
      for i in $(seq "$NUM_PREFILL" $((NUM_PREFILL + NUM_DECODE - 1))); do
        ROUTER_ARGS+=(--decode "http://${JS_NAME}-@JOB@-$((i / @SLICE@))-$((i % @SLICE@)).${JS_NAME}:@EPORT@")
      done
      if [ -n "${ROUTER_SESSION_HEADER:-}" ]; then ROUTER_ARGS+=(--mini-lb-session-header "$ROUTER_SESSION_HEADER"); fi
      @STICKY_FN@
      if [ "${ROUTER_KIND:-minilb}" = "gateway" ]; then
        # The router as the image ships it (SGLang Model Gateway, no mini-lb): sticky routing on the client's
        # X-SMG-Routing-Key with --prefill-policy manual, or prefix matching with cache_aware.
        # shellcheck disable=SC2086
        # The mapped tree's router sources shadow the installed package and carry no compiled gateway: run the
        # installed one (drop the tree's bindings from PYTHONPATH for this process only).
        # The gateway answers /health with no workers registered and gives up registering after a few minutes,
        # so it is started only once every engine answers (the bench waits for the router's port).
        (
          for u in "${ROUTER_ARGS[@]}"; do
            case "$u" in http*) until curl -sf -m 5 "$u/health" > /dev/null; do sleep 10; done;; esac
          done
          PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | tr ':' '\n' | grep -v 'sgl-model-gateway' | paste -sd: -)" \
          exec python3 -m sglang_router.launch_router --pd-disaggregation \
            --prefill-policy "${ROUTER_PREFILL_POLICY:?}" --decode-policy "${ROUTER_DECODE_POLICY:?}" \
            $(printf '%s' "${ROUTER_EXTRA:-}" | tr ',' ' ') "${ROUTER_ARGS[@]}" \
            --host 0.0.0.0 --port @RPORT@
        ) > >(tee -a "${CDK_OUTPUT_DIR:-/tmp}/router.log") 2>&1 &
      elif [ "${ROUTER_KIND:-minilb}" = "stickyproxy" ]; then
        sticky_router_start
      else
      python3 -m sglang_router.launch_router --pd-disaggregation --mini-lb \
        --mini-lb-policy "${ROUTER_POLICY:?}" "${ROUTER_ARGS[@]}" \
        --host 0.0.0.0 --port @RPORT@ > >(tee -a "${CDK_OUTPUT_DIR:-/tmp}/router.log") 2>&1 &
      fi
      # Engine metrics once a minute into the job outputs: read-only GETs of each engine's /metrics, kept to the
      # scheduler stage clock, the queue and pool gauges and the token counters. ENGINE_METRICS_S=0 turns it off.
      if [ -n "${CDK_OUTPUT_DIR:-}" ] && [ "${ENGINE_METRICS_S:-60}" != "0" ]; then
        (
          set +x
          mkdir -p "$CDK_OUTPUT_DIR"
          KEEP='^sglang:(scheduler_(stage|idle|process_cpu)_seconds_total|scheduler_iterations_total|forward_execution_seconds_total|num_(running|queue)_reqs|num_decode_(prealloc|transfer)_queue_reqs|num_prefill_(inflight|bootstrap)_queue_reqs|(kv|window)_(used|available|evictable)_tokens|hicache_host_used_tokens|(prompt|cached|generation|evicted|load_back|backuped|hicache_backup|prefill_effective|realtime)_tokens_total|num_requests_total|spec_verify_calls_total|num_retracted_requests_total|kv_transfer_oldest_inflight_age_seconds|(eviction_duration_seconds|load_back_duration_seconds|hicache_backup_duration_seconds|queue_time_seconds|kv_transfer_latency_ms|kv_transfer_alloc_ms|kv_transfer_total_mb|kv_transfer_speed_gb_s)_(sum|count))[ {]'
          while :; do
            ts=$(date +%s); r=prefill; n=0
            for u in "${ROUTER_ARGS[@]}"; do
              case "$u" in
                --prefill) r=prefill ;;
                --decode) r=decode ;;
                http*) { curl -sf -m 8 "$u/metrics" 2>/dev/null | grep -E "$KEEP" | sed "s|^|$ts $r$n |" >> /tmp/engine_metrics.txt; } || true; n=$((n + 1)) ;;
              esac
            done
            { gzip -c /tmp/engine_metrics.txt > /tmp/engine_metrics.txt.gz && cp /tmp/engine_metrics.txt.gz "$CDK_OUTPUT_DIR/engine_metrics.txt.gz"; } 2>/dev/null || true
            sleep "${ENGINE_METRICS_S:-60}"
          done
        ) &
      fi
    fi
    ROLE=decode; if [ "${GIDX:?}" -lt "${NUM_PREFILL:?}" ]; then ROLE=prefill; fi
    if printf '%s' "$ROLE_ENV_JSON" | grep -qE 'MUSE_DIAG_LOG[\\]*":[ ]*[\\]*"1' && [ -n "${CDK_OUTPUT_DIR:-}" ]; then
      # Diagnostic runs: the device launch log and the scheduler's diagnostic lines, complete, kept on local
      # disk and copied to the job outputs every 4 minutes (the archived server log keeps only its tail).
      set +x
      DIAG=/tmp/diag-$ROLE.txt
      mkdir -p "$CDK_OUTPUT_DIR"
      # Also the size of the compile cache (MB, files), to judge whether keeping it across jobs is practical.
      diag_copy() {
        { echo "$(date -u +%H:%M:%S) $(du -sm "$SGLANG_CACHE_DIR" 2>/dev/null | cut -f1) MB $(find "$SGLANG_CACHE_DIR" -type f 2>/dev/null | wc -l) files" >> "$CDK_OUTPUT_DIR/sglang-cache-size-$ROLE.txt"; } 2>/dev/null || true
        gzip -c "$DIAG" > "/tmp/diag-$ROLE.txt.gz" 2>/dev/null && cp "/tmp/diag-$ROLE.txt.gz" "$CDK_OUTPUT_DIR/diag-$ROLE.txt.gz"
      }
      ( while :; do sleep 240; diag_copy; done ) &
      if [ "${COMPILE_CACHE_SAVE:-0}" = 1 ]; then
        # In 1 GB parts: the output directory is a gcsfuse mount, which holds a file on the node's disk until it
        # is closed. Files of the last minute are left out: one may still be written by a compile of the warm-up.
        ( set -o pipefail
          until curl -sf -m 5 "http://localhost:$ENGINE_PORT/health" > /dev/null; do sleep 10; done
          t0=$(date +%s); out="$CDK_OUTPUT_DIR/sglang-cache-$ROLE"
          if ( cd "$SGLANG_CACHE_DIR" && find . -type f -mmin +1 -print0 | tar --null -T - -cf - ) | split -b 1024m -d -a 3 - "$out.tar."; then
            ls "$out.tar."* | wc -l > "$out.parts"
            echo "compile cache saved: $(cat "$out.parts") parts, $(du -smc "$out.tar."* | tail -1 | cut -f1) MB, $(( $(date +%s) - t0 )) s"
          else
            echo "compile cache not saved"; rm -f "$out.tar."* "$out.parts"
          fi ) &
      fi
      trap diag_copy TERM EXIT
      bash "$LAUNCHER" "$ROLE" @CONC@ 2>&1 \
        | tee >(grep --line-buffered -aE 'dflash draft parity|spec compile policy|Fatal Python error|Current thread|Thread 0x|Segfault|SIGSEGV|SIGABRT|terminate called|unknown>|Executables|SCHEDITER|SCHEDSTAGE|ROUTEHIST|PPTICK|PPBOOT|PPFORM |prefill_hol_bypass:|PP prefill row released|PP load-ahead|Decode batch|Prefill batch|KV free fence|copy-ahead|Blocking on a KV backup|Recompute diag|Load-back wait diag|Window host eviction diag|Prefill defer diag|is not supported on this|dram-offload|SWA drop diag|SWA sync backup diag|Cache wait diag|SWA host eviction|Detailed error|UserFatal|halted|RuntimeError|Traceback|Scheduler hit an exception|Spec step diag|PD admit drain|File ./workspace|Error: |core location|megakernel built|data plane NIC|InitTransportServer|RaidenKVManager|Raiden KV transfer ready|raiden-landing|raiden-cut|pool size|max_total_num_tokens|host pool' > "$DIAG")
      RC=${PIPESTATUS[0]}
      diag_copy
      exit $RC
    fi
    exec bash "$LAUNCHER" "$ROLE" @CONC@
  |||,
  { CODE: codeMountPath, JOB: serverJobName, EPORT: enginePort, BPORT: bootstrapPort, RPORT: routerPort, CONC: serverConcurrency, SLICE: podsPerServerJob, STICKY_FN: stickyRouterFn }
);

local serverEnv =
  {
    MODEL_NAME: modelName,
    DRAFT_MODEL_NAME: draftModelName,
    MODEL_ROOT: modelRoot,
    ENGINE_PORT: enginePort,
    BOOTSTRAP_PORT: bootstrapPort,
    SERVER_CONCURRENCY: serverConcurrency,
    PREFILL_ARGS: prefillArgs,
    DECODE_ARGS: decodeArgs,
    PREFILL_ENV: prefillEnv,
    DECODE_ENV: decodeEnv,
    TPU_SYNC_WHEEL: tpuSyncWheel,
    DECODE_CODE: cdk.var('DECODE_CODE', ''),
    // The anvil-jax0112 image ships 20261103; upstream main pins this one and the pp-to-tp transfer needs it.
    // TPU_SYNC_VERSION=none keeps the image's own tpu-sync wheel (an empty value falls back to the default).
    TPU_SYNC_VERSION: std.strReplace(cdk.var('TPU_SYNC_VERSION', '0.0.1.dev20261112081648'), 'none', ''),
    CONTEXT_LEN: contextLen,
    SERVER_CONFIG_MODULE: serverConfigModule,
    SERVER_ARGS_OVERRIDES: serverArgsOverrides,
    RUNTIME_ENV_OVERRIDES: runtimeEnvOverrides,
    NUM_PREFILL: numPrefill,
    NUM_DECODE: numDecode,
    ROUTER_POLICY: routerPolicy,
    ROUTER_SESSION_HEADER: routerSessionHeader,
    ROUTER_KIND: routerKind,
    ROUTER_PREFILL_POLICY: routerPrefillPolicy,
    ROUTER_DECODE_POLICY: routerDecodePolicy,
    ROUTER_EXTRA: routerExtra,
  }
  + (if routerKind != 'stickyproxy' then {} else {
       STICKY_HEADER: stickyHeader,
       STICKY_WINDOW_S: stickyWindowS,
       STICKY_SUMMARY_S: stickySummaryS,
       STICKY_KEEPALIVE_S: stickyKeepaliveS,
       STICKY_AFFINITY_TTL_S: stickyAffinityTtlS,
       STICKY_PREFIX_BLOCK_CHARS: stickyPrefixBlockChars,
       STICKY_PREFIX_MIN_LEAD_BLOCKS: stickyPrefixMinLead,
       STICKY_PREFIX_BALANCE_SLACK: stickyPrefixBalanceSlack,
       STICKY_SUBROUTER: stickySubrouter,
     })
  + agentx.megascaleOff
  + cdk.jobSetNameEnv
  + singleHostTpuEnv
  + podIndexEnv
  + {
    // Gated repo: everything is local, never ask the Hub.
    HF_HUB_OFFLINE: '1',
    TRANSFORMERS_OFFLINE: '1',
    SGLANG_WARMUP_TIMEOUT: '3600',
    SGLANG_CACHE_DIR: modelRoot + '/sglang-cache',
    [if compileCacheSave then 'COMPILE_CACHE_SAVE']: '1',
    DEBUG_IDLE: if debugIdle then '1' else '0',
    GET_HOST_METRICS: '0',
    PJRT_DEVICE: 'TPU',
    TPU_VMODULE: 'tpu_pjrt_client=1,pjrt_stream_executor_client=1,tpu_pjrt_compiler_utils=1',
    TPU_STDERR_LOG_LEVEL: '0',
  };

local serverJob = cdk.job(
  name=serverJobName,
  replicas=serverJobReplicas,
  parallelism=podsPerServerJob,
  completions=podsPerServerJob,
  ttlSeconds=900,
  podSpec=cdk.tpuNodeSelector(accelerator, nodeTopology)
          + { nodeSelector+: { 'cloud.google.com/gke-accelerator-count': std.toString(chips) } }
          // No nodepool pin: cdk rejects a gke-nodepool nodeSelector, so spot placement cannot be avoided.
          + { initContainers: [fetchContainer] },
  volumes=[
    modelVolume,
    agentx.memoryVolume('dshm'),
  ],
  containers=[
    cdk.container(
      name=serverJobName,
      image=serverImage,
      script=if ownerLauncher then ownerServerScript else serverScript,
      env=serverEnv,
      resources=dropEphemeral(cdk.tpuResources(chips, cpu='200', memory='900Gi', ephemeralStorage='100Gi')),
      volumeMounts=[
        agentx.mount('model-storage', modelRoot),
        agentx.mount('dshm', '/dev/shm'),
      ],
    ),
  ],
);

// ---------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------

// The tokenizer comes from the GCS mirror (the HF repo is gated). MODEL is what InferenceX
// hands aiperf as --tokenizer; SERVED_MODEL_NAME is the wire name the server registered.
local prelude = agentx.fill(
  |||
    # On offline CDK clusters the older image cannot write results.json.
    if [ "${CDK_OFFLINE_RESULT_UPDATE:-}" = 1 ]; then
      mkdir -p "$CDK_OUTPUT_DIR" /tmp/cdk-bin
      gcloud storage cp -q gs://cloud-devkit/tools/result-updater /tmp/cdk-bin/result-updater || exit 1
      chmod 0755 /tmp/cdk-bin/result-updater || exit 1
      export PATH="/tmp/cdk-bin:$PATH"
      result-updater --help >/dev/null 2>&1 || exit 1
    fi
    export TPU_PJRT_EVENT_TRACE_ENABLE="0"
    export INFMAX_CONTAINER_WORKSPACE="/root/cloud-devkit/InferenceX"
    export AIPERF_DIR="/root/cloud-devkit/InferenceX/utils/aiperf"
    # Images after 2026-09-19 keep aiperf defaults (AIPERF_PYTHON_VERSION, ...) here and
    # benchmark_lib.sh asserts them without sourcing it; source first so the exports below win.
    if [ -f "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/runtime_settings.sh" ]; then
      source "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/runtime_settings.sh"
    fi
    export AIPERF_EXPERIMENTAL_FAST="@FAST@"
    export DURATION="@DURATION@"

    mkdir -p "$HF_HOME"
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

    TOKENIZER_DIR=/tmp/tokenizer/@MODEL@
    mkdir -p "$TOKENIZER_DIR"
    for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
             chat_template.jinja generation_config.json; do
      gcloud storage cp "@GCS@/@MODEL@/$f" "$TOKENIZER_DIR/" \
        || { echo "cannot fetch $f from @GCS@/@MODEL@"; exit 1; }
    done
    export MODEL="$TOKENIZER_DIR"
    export SERVED_MODEL_NAME="@MODEL@"
    source "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/benchmark_lib.sh"
  |||,
  { FAST: if fastMode then '1' else '0', DURATION: duration, MODEL: modelName, GCS: gcsCkptRoot }
);

local datasetInit = agentx.fill(
  |||
    export WEKA_LOADER_OVERRIDE=@LOADER@
    resolve_trace_source 2>/dev/null || true
  |||,
  { LOADER: traceLoader }
);

// Per-level deltas of sglang's counters, exported under the names agentx_metrics.py reads.
// sglang counts a request at finish: drafts = verify calls, accepted = generated - verify
// calls (so 1 + accepted/drafts is sglang's accept length); prefix hits are device-cached
// prompt tokens over all prompt tokens.
local sglangScrape = |||
  sglang_metric() {
    local v
    v=$(curl -sf "${VLLM_URL}/metrics" 2>/dev/null | awk -v n="sglang:$1" -v f="${2:-}" \
      '{k=$1; sub(/\{.*/, "", k); if (k==n && (f=="" || index($0, f))) s+=$NF} END {printf "%.0f", s+0}') || v=""
    case "$v" in
      ''|*[!0-9]*) echo 0 ;;
      *) echo "$v" ;;
    esac
  }
  if ! declare -F _orig_run_agentic_replay >/dev/null; then
    eval "_orig_run_agentic_replay() $(declare -f run_agentic_replay_and_write_outputs | tail -n +2)"
    run_agentic_replay_and_write_outputs() {
      local v0 g0 p0 c0 rc
      v0=$(sglang_metric spec_verify_calls_total)
      g0=$(sglang_metric generation_tokens_total)
      p0=$(sglang_metric prompt_tokens_total)
      c0=$(sglang_metric cached_tokens_total 'cache_source="device"')
      if [ "@SANITY@" = "1" ]; then
        # No here-document: fill() re-indents these lines. Python lines carry a | marker that sed strips.
        SANITY_CODE='
          |import json, os, urllib.request
          |url = os.environ["VLLM_URL"].rstrip("/") + "/v1/chat/completions"
          |model = os.environ.get("SERVED_MODEL_NAME", "")
          |story = " ".join(
          |    "Fact %d: the warehouse in city %d stores %d crates of item %d." % (i, i % 37, 100 + 7 * i, i % 11)
          |    for i in range(1, 260)
          |)
          |prompts = [
          |    "What is the capital of France? Answer in one short sentence.",
          |    "Compute 17 * 23 and explain the steps briefly.",
          |    story + " Question: how many crates does Fact 5 mention, and how many does Fact 250 mention?",
          |]
          |for i, p in enumerate(prompts):
          |    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0}
          |    try:
          |        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
          |        r = json.load(urllib.request.urlopen(req, timeout=300))
          |        m = r["choices"][0]["message"]
          |        text = (m.get("reasoning_content") or "") + " || " + (m.get("content") or "")
          |        print("SANITY_OUT %d prompt_tokens=%s %s" % (i, r.get("usage", {}).get("prompt_tokens"), json.dumps(text[:700])), flush=True)
          |    except Exception as e:
          |        print("SANITY_OUT %d ERROR %r" % (i, e), flush=True)
        '
        VLLM_URL="${VLLM_URL:-}" SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${MODEL_NAME:-}}" python3 -c "$(printf "%s" "$SANITY_CODE" | sed "s/^ *|//")" || true
      fi
      if [ "@KVVAL@" = "1" ]; then
        KVVAL_CODE='
          |import json, os, random, time, urllib.request
          |url = os.environ["VLLM_URL"].rstrip("/") + "/v1/chat/completions"
          |model = os.environ.get("SERVED_MODEL_NAME", "")
          |N = int(os.environ.get("KVVAL_PROMPTS", "24"))
          |PAIRS = int(os.environ.get("KVVAL_PAIRS", "6000"))
          |ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
          |GROW = int(os.environ.get("KVVAL_GROW_PAIRS", "0"))
          |FORK = int(os.environ.get("KVVAL_FORK_PCT", "0"))
          |def prompt(i, r=0):
          |    rng = random.Random(1000 + i)
          |    items = ["item%d=%d" % (k, rng.randrange(100000)) for k in range(PAIRS)]
          |    # KVVAL_FORK_PCT: every later round changes the text (no value) at that share of the prompt, elsewhere each
          |    # round, so it repeats a long prompt and changes part-way as a sub-agent with the context of its parent does.
          |    if FORK and r:
          |        items[min(PAIRS - 1, PAIRS * (FORK + 7 * r) // 100)] += " (edited in round %d)" % r
          |    body = " ".join(items)
          |    # KVVAL_GROW_PAIRS: every later round appends one more appendix, so the earlier prompt is a strict
          |    # prefix and each turn leaves new device-only KV behind, like a growing conversation.
          |    for rr in range(r if GROW else 0):
          |        g = random.Random(500000 + 1000 * rr + i)
          |        body += " Appendix %d: " % rr + " ".join("extra%d_%d=%d" % (rr, k, g.randrange(100000)) for k in range(GROW))
          |    q = " Question: list the values of " + ", ".join("item%d" % k for k in ASK) + ". Write one line per item in the form itemN=value and nothing else."
          |    return "Document %d. " % i + body + q
          |def ask(i, tag, r=0):
          |    body = {"model": model, "messages": [{"role": "user", "content": prompt(i, r)}], "max_tokens": int(os.environ.get("KVVAL_MAX_TOKENS", "500")), "temperature": 0}
          |    t = time.time()
          |    try:
          |        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
          |        r = json.load(urllib.request.urlopen(req, timeout=3600))
          |        m = r["choices"][0]["message"]
          |        u = r.get("usage", {})
          |        text = (m.get("reasoning_content") or "") + " || " + (m.get("content") or "")
          |        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
          |        print("KVVAL %s %d prompt_tokens=%s cached=%s secs=%.1f out=%s" % (tag, i, u.get("prompt_tokens"), cached, time.time() - t, json.dumps(text[-1200:])), flush=True)
          |        return text
          |    except Exception as e:
          |        print("KVVAL %s %d ERROR %r" % (tag, i, e), flush=True)
          |        return None
          |CONC = int(os.environ.get("KVVAL_CONC", "1"))
          |ROUNDS = int(os.environ.get("KVVAL_ROUNDS", "2"))
          |FRESH = int(os.environ.get("KVVAL_FRESH", "0"))
          |FRESH_PAIRS = int(os.environ.get("KVVAL_FRESH_PAIRS", "1500"))
          |def gsm8k(limit):
          |    # KVVAL_GSM8K=<questions> (1319 = all): InferenceX gsm8k.yaml prompt, 5 shots, temperature 0, CONC at a time.
          |    import concurrent.futures, re
          |    base = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
          |    rows = lambda f: [json.loads(l) for l in urllib.request.urlopen(base + f, timeout=300).read().decode().splitlines() if l]
          |    ask_q = lambda d: "Question: " + d["question"] + "\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer:"
          |    shots = "\n\n".join(ask_q(d) + " " + d["answer"] for d in rows("train.jsonl")[:5])
          |    norm = lambda x: x.replace(",", "").replace("$", "").rstrip(".")
          |    def one(d):
          |        body = {"model": model, "messages": [{"role": "user", "content": shots + "\n\n" + ask_q(d)}], "max_tokens": int(os.environ.get("KVVAL_MAX_TOKENS", "8192")), "temperature": 0}
          |        try:
          |            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
          |            r = json.load(urllib.request.urlopen(req, timeout=7200))
          |            c = r["choices"][0]; text = c["message"].get("content") or ""
          |            got = re.findall(r"#### (\-?[0-9.,]+)", text)
          |            return (bool(got) and norm(got[-1]) == norm(d["answer"].split("#### ")[-1]), bool(got), c.get("finish_reason") == "length", False)
          |        except Exception as e:
          |            print("GSM8K_ERROR %r" % e, flush=True)
          |            return (False, False, False, True)
          |    test = rows("test.jsonl")[:limit]; t0 = time.time(); out = []
          |    with concurrent.futures.ThreadPoolExecutor(max_workers=CONC) as ex:
          |        for x in ex.map(one, test):
          |            out.append(x)
          |            if len(out) % 100 == 0 or len(out) == len(test):
          |                n = len(out); print("GSM8K n=%d score=%.4f no_answer=%d cut=%d errors=%d conc=%d secs=%.0f" % (n, sum(o[0] for o in out) / n, sum(not o[1] for o in out), sum(o[2] for o in out), sum(o[3] for o in out), CONC, time.time() - t0), flush=True)
          |if int(os.environ.get("KVVAL_GSM8K", "0")):
          |    gsm8k(int(os.environ["KVVAL_GSM8K"]))
          |    print("GSM8K_DONE", flush=True)
          |    time.sleep(float(os.environ.get("KVVAL_TAIL_SLEEP", "0")))
          |    raise SystemExit(0)
          |if CONC <= 1 and ROUNDS == 2 and FRESH == 0:
          |    first = [ask(i, "round1") for i in range(N)]
          |    second = [ask(i, "round2") for i in range(N)]
          |    same = [i for i in range(N) if first[i] is not None and first[i] == second[i]]
          |    bad = [i for i in range(N) if i not in same]
          |    print("KVVAL_SUMMARY prompts=%d round2_equals_round1=%d differing=%s errors=%d" % (N, len(same), bad, sum(x is None for x in first + second)), flush=True)
          |else:
          |    # Concurrent rounds: every round sends the N long prompts (cached after round 1) interleaved with FRESH
          |    # short prompts no round has seen, CONC at a time, so a queued long prompt that must load its prefix
          |    # from host shares the queue with requests that need no load.
          |    import concurrent.futures
          |    def fresh(r, j):
          |        rng = random.Random(900000 + 1000 * r + j)
          |        doc = " ".join("item%d=%d" % (k, rng.randrange(100000)) for k in range(FRESH_PAIRS))
          |        body = {"model": model, "messages": [{"role": "user", "content": "Fresh %d-%d. %s Question: what is the value of item7? Answer in the form item7=value." % (r, j, doc)}], "max_tokens": 64, "temperature": 0}
          |        t = time.time()
          |        try:
          |            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
          |            json.load(urllib.request.urlopen(req, timeout=3600))
          |            print("KVFRESH round%d %d secs=%.1f" % (r, j, time.time() - t), flush=True)
          |        except Exception as e:
          |            print("KVFRESH round%d %d ERROR %r" % (r, j, e), flush=True)
          |    for r in range(1, ROUNDS + 1):
          |        jobs = []
          |        per = max(1, FRESH // max(N, 1)) if FRESH else 0
          |        j = 0
          |        for i in range(N):
          |            jobs.append(("long", i))
          |            for _ in range(per):
          |                if j < FRESH:
          |                    jobs.append(("fresh", j)); j += 1
          |        t0 = time.time()
          |        with concurrent.futures.ThreadPoolExecutor(max_workers=CONC) as ex:
          |            futs = [ex.submit(ask, i, "round%d" % r, r - 1) if kind == "long" else ex.submit(fresh, r, i) for kind, i in jobs]
          |            for f in futs:
          |                f.result()
          |        print("KVVAL_ROUND round%d prompts=%d fresh=%d conc=%d secs=%.1f" % (r, N, j, CONC, time.time() - t0), flush=True)
          |    time.sleep(float(os.environ.get("KVVAL_TAIL_SLEEP", "0")))
        '
        VLLM_URL="${VLLM_URL:-}" SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${MODEL_NAME:-}}" python3 -c "$(printf "%s" "$KVVAL_CODE" | sed "s/^ *|//")" || true
      fi
      if [ "@KVONLY@" = "1" ]; then echo "KVVAL_ONLY: validation rounds done, no replay"; exit 0; fi
      _orig_run_agentic_replay "$@"
      rc=$?
      local dv=$(( $(sglang_metric spec_verify_calls_total) - v0 ))
      local dg=$(( $(sglang_metric generation_tokens_total) - g0 ))
      export SPEC_DECODE_DRAFTS_DELTA=$dv
      export SPEC_DECODE_DRAFT_TOKENS_DELTA=$(( dv * @SPEC_STEPS@ ))
      export SPEC_DECODE_ACCEPTED_TOKENS_DELTA=$(( dg - dv ))
      export PREFIX_CACHE_QUERIES_DELTA=$(( $(sglang_metric prompt_tokens_total) - p0 ))
      export PREFIX_CACHE_HITS_DELTA=$(( $(sglang_metric cached_tokens_total 'cache_source="device"') - c0 ))
      echo "SGLANG c${conc}: verify=${dv} gen=${dg} prompt=${PREFIX_CACHE_QUERIES_DELTA} cached=${PREFIX_CACHE_HITS_DELTA}"
      return $rc
    }
  fi
|||;

local durationRewrites = if !customDuration then [] else [
  agentx.fill(
    |||
      REPLAY_CMD=$(echo "$REPLAY_CMD" | sed -E 's/--benchmark-duration [0-9]+/--benchmark-duration @DURATION@/')
      if [ "@DURATION@" -lt 900 ] && [[ "$REPLAY_CMD" != *"--unsafe-override"* ]]; then
        REPLAY_CMD="$REPLAY_CMD --unsafe-override"
      fi
    |||,
    { DURATION: duration }
  ),
];

// FAILED_REQUEST_THRESHOLD (a fraction, e.g. 0.5) replaces aiperf's failed-request limit so a run with transfer
// aborts still completes its measured phase; unset keeps the client's default (0.1).
local failThreshold = cdk.var('FAILED_REQUEST_THRESHOLD', '');
local thresholdRewrites = if failThreshold == '' then [] else [
  agentx.fill(
    |||
      if [[ "$REPLAY_CMD" == *"--failed-request-threshold"* ]]; then
        REPLAY_CMD=$(echo "$REPLAY_CMD" | sed -E 's/--failed-request-threshold[= ][0-9.]+/--failed-request-threshold @THRESHOLD@/g')
      else
        REPLAY_CMD="$REPLAY_CMD --failed-request-threshold @THRESHOLD@"
      fi
    |||,
    { THRESHOLD: failThreshold }
  ),
];

local benchJob = agentx.benchJob(
  name=benchJobName,
  host=cdk.host(serverJobName),
  port=routerPort,
  image=clientImage,
  concurrencies=concurrencies,
  resultFilePrefix='muse_spark_tpu_v7x_sglang_pd_ix_conc_',
  benchName=benchName,
  tpuChips=(numPrefill + numDecode) * chips,
  prelude=prelude,
  datasetInit=datasetInit,
  exports={
    KV_OFFLOADING: 'none',
    PRECISION: 'fp4',
    FRAMEWORK: 'sglang',
    IS_MULTINODE: 'false',
    TP: tensorParallelSize,
    EP_SIZE: 1,
    // Asserted by validate_required_agentic_server_metrics in images after 2026-09-19. A TPU
    // host has no GPU power monitor, so power stays best-effort; no PP or prefill CP here.
    REQUIRE_POWER: '0',
    PP_SIZE: '8',
    PCP_SIZE: '1',
  },
  replayRewrites=[agentx.fill(sglangScrape, { SPEC_STEPS: specDraftTokens, SANITY: if sanityPrompts then '1' else '0', KVVAL: if kvValidate then '1' else '0', KVONLY: if kvValidateOnly then '1' else '0' })] + durationRewrites + thresholdRewrites,
  // 533 GB rsync plus the cold compile of target, draft and megakernel.
  waitTimeoutSeconds=10800,
  env={
    HF_HOME: '/tmp/hf_cache',
    // The client installs datasets with an unpinned pyarrow when the servers come up; pyarrow 27.0.0 (2026-12-21 09:57 UTC) cannot
    // parse the trace file. Resolve the client's packages as of that morning. CLIENT_ENV can override the date.
    UV_EXCLUDE_NEWER: '2026-12-21T09:00:00Z',
    CLIENT_CONCURRENCIES: std.join(' ', [std.toString(c) for c in concurrencies]),
    AIPERF_EXPERIMENTAL_FAST: if fastMode then '1' else '0',
    DURATION: duration,
  } + clientEnv,
  resources=dropEphemeral({
    local disk = { 'ephemeral-storage': '64Gi' },
    // The client and its tmpfs /tmp reached ~27Gi on the full trace; with no request,
    // kubelet evicted it from a packed CPU node.
    requests: disk { memory: '64Gi' },
    limits: disk,
  }),
  volumes=[
    agentx.memoryVolume('dshm'),
    agentx.memoryVolume('sidecar-tmp'),
  ],
  volumeMounts=[
    agentx.mount('sidecar-tmp', '/tmp'),
    agentx.mount('dshm', '/dev/shm'),
  ],
);

cdk.jobSet(
  jobName,
  successPolicy=cdk.succeedWhen([if debugIdle then serverJobName else benchJobName]),
  // MAX_RESTARTS > 0 lets the JobSet start over after an eviction (spot loss, queue preemption) instead of failing.
  failurePolicy={ maxRestarts: cdk.numVar('MAX_RESTARTS', 0) },
  jobs=[serverJob] + (if debugIdle then [] else [benchJob]),
)
