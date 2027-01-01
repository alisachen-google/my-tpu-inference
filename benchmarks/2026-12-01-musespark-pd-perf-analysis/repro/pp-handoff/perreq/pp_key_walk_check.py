"""Replay identical synthetic insert operations and compare exact state across revisions.

Run with the test_unified_radix_offsets module and the selected serving
revision on PYTHONPATH. Outputs a digest over synthetic values only.
"""

import hashlib
import random
from unittest.mock import patch

import torch
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from test_unified_radix_offsets import FULL, insert, key, make_tree


def tensor(x):
    return None if x is None else x.tolist()


def exercise(seed=27419, count=250):
    rng = random.Random(seed)
    signatures = hashlib.sha256()

    def record(*items):
        signatures.update(repr(items).encode())
        signatures.update(b"\n")

    operations = barriers = checks = 0
    for bigram in (False, True):
        for page in (1, 2, 8, 32):
            for host in (False, True):
                tree = make_tree(page, bigram)
                history = []
                for i in range(count):
                    prior = rng.choice(history) if history else []
                    share = rng.randrange(len(prior) + 1)
                    end = page * rng.randrange(1, 22)
                    values = (
                        prior[: min(share, end)] if rng.randrange(5) else prior[:end]
                    )
                    values += [
                        rng.randrange(23) for _ in range(end + bigram - len(values))
                    ]
                    history.append(values)
                    salt = "one" if rng.randrange(7) else "two"
                    k = key(values, bigram=bigram, salt=salt)
                    if host:
                        result = tree.insert_host(
                            tree.root_node.id,
                            k,
                            torch.arange(end) + i * 10000,
                            [str(i * 1000 + j) for j in range(end // page)],
                        )
                        record(
                            "host",
                            result.prefix_len,
                            result.total_len,
                            result.inserted_host_node,
                            result.host_insert_dropped,
                        )
                    else:
                        start = rng.randrange(end + 1)
                        with patch.object(
                            tree, "_is_deferrable_action", return_value=(i % 3 != 0)
                        ):
                            result, n = insert(
                                tree,
                                k,
                                priority=rng.randrange(7),
                                output_start=start,
                                track_adopted_ranges=True,
                                rotation_base=(0 if i % 5 else 1),
                            )
                        barriers += n
                        record(
                            "device",
                            result.prefix_len,
                            result.last_device_node,
                            result.adopted_ranges,
                            result.rotation_tail_declined,
                            n,
                        )
                    operations += 1
                    if i % 7 == 0:
                        probe = key(
                            values,
                            bigram=bigram,
                            salt=salt,
                            limit=rng.randrange(0, len(values) + 1),
                        )
                        record("pin", tree.match_full_device_prefix(probe))
                        if not host:
                            got = tree.match_prefix(MatchPrefixParams(key=probe))
                            record(
                                "match",
                                got.device_prefix_len,
                                got.last_device_node,
                                got.full_kv_hit_length,
                            )
                        checks += 1
                    record(
                        "walk",
                        [
                            (node.id, lo, n)
                            for node, lo, n in tree._walk_span(k, len(k))
                        ],
                    )
                pending = [tree.root_node]
                order = []
                while pending:
                    n = pending.pop()
                    pending.extend(n.children.values())
                    if n is tree.root_node:
                        continue
                    order.append((n.last_access_time, n.id))
                    data = n.component_data[FULL]
                    record(
                        "node",
                        n.id,
                        n.parent.id,
                        n.priority,
                        n.output_offset,
                        n.created_output_offset,
                        n.rotation_base,
                        n.key.cache_salt,
                        n.key.extra_key,
                        n.key.is_bigram,
                        list(n.key.token_ids),
                        tensor(data.value),
                        tensor(data.host_value),
                        n.hash_value,
                        n.hit_count,
                    )
                record("recency", [i for _, i in sorted(order)])
    print(
        "operations",
        operations,
        "barriers",
        barriers,
        "probes",
        checks,
        "state",
        signatures.hexdigest(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    exercise()
