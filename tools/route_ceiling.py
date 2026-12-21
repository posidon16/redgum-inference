"""Offline upper estimate of host-limited decode rate for one committed route trace.

The trace contains 40 rows per target token. Each row is the layer index,
the number of permanent GPU hits and six expert IDs as native uint16 values.
Capture with REDGUM_COMMITTED_ROUTES on a controlled decode workload only.
Slice out prompts by specifying aligned byte offsets or use zero-prompt cache hits.
"""
import argparse
from array import array
from collections import Counter
import heapq
import json
from pathlib import Path


LAYERS = 40
EXPERTS = 384
SELECTED = 6
RECORD_SIZE = 16
EXPERT_BYTES = 2 * 9_134_080


def parse(path, begin, end):
    if begin < 0 or end <= begin or begin % RECORD_SIZE or (end-begin) % (LAYERS*RECORD_SIZE):
        raise ValueError("expected complete target tokens")
    stream = array("H")
    with path.open("rb") as f:
        f.seek(begin)
        stream.fromfile(f, (end-begin)//2)
    refs = array("H")
    hits = 0
    for i in range(0, len(stream), 8):
        layer = stream[i]
        ids = stream[i+2:i+8]
        if (layer != i//8 % LAYERS or stream[i+1] > SELECTED or max(ids) >= EXPERTS
                or len(set(ids)) != SELECTED):
            raise ValueError(f"invalid route at offset {begin+i*2}")
        refs.extend(layer*EXPERTS+x for x in ids)
        hits += stream[i+1]
    return refs, hits


def groups(refs, width):
    step = LAYERS*SELECTED*width
    for start in range(0, len(refs), step):
        yield set(refs[start:start+step])


def oracle(blocks, capacity):
    """Minimum loads with empty initial cache and free bypass.

    Treat each block as a set. All weights in the cache at entry can serve
    hits, even if later evicted. All misses in a block are fetched only once.
    Keep the closest future uses from the union of cache and block. This is
    farthest-future replacement with permission to bypass on any miss.
    """
    if capacity < 0:
        raise ValueError("negative capacity")
    next_use = {}
    future = []
    for i in reversed(range(len(blocks))):
        future.append({x: next_use.get(x, len(blocks)) for x in blocks[i]})
        for x in blocks[i]:
            next_use[x] = i
    live, heap = {}, []
    cost = 0
    for block in reversed(future):
        for x, pos in block.items():
            cost += x not in live
            live[x] = pos
            heapq.heappush(heap, (-pos, x))
        while len(live) > capacity:
            pos, x = heapq.heappop(heap)
            if live.get(x) == -pos:
                del live[x]
        if len(heap) > 4*capacity:
            heap = [(-v, x) for x, v in live.items()]
            heapq.heapify(heap)
    return cost


def report(refs, hits, width, capacity, bandwidth):
    tokens = len(refs)//(LAYERS*SELECTED)
    blocks = list(groups(refs, width))
    uses = sum(map(len, blocks))
    fixed = sum(count for _, count in Counter(x for b in blocks for x in b).most_common(capacity))
    # Grant a free initial cache. One prefetched expert can save at most
    # one initial load. All cache traffic, writes and computation are free.
    misses = max(0, oracle(blocks, capacity)-capacity)
    per_token = misses*EXPERT_BYTES/tokens/1e9
    return dict(tokens=tokens, width=width, capacity=capacity,
                actual_permanent_hit_pct=round(100*hits/len(refs), 2),
                repeated_in_block_pct=round(100*(1-uses/len(refs)), 2),
                best_static_GB_per_token=round((uses-fixed)*EXPERT_BYTES/tokens/1e9, 4),
                oracle_GB_per_token=round(per_token, 4),
                oracle_GBps_at_240=round(240*per_token, 2),
                optimistic_tps={str(x): round(x/per_token, 2) if misses else None for x in bandwidth})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--widths", nargs="+", type=int, default=[1, 4, 6, 16])
    p.add_argument("--capacity", type=int, default=2560)
    p.add_argument("--bandwidth", nargs="+", type=float, default=[115., 153.6])
    args = p.parse_args()
    if min(args.widths) < 1 or min(args.bandwidth) <= 0:
        p.error("width and bandwidth must be positive")
    end = args.end if args.end is not None else args.path.stat().st_size
    refs, hits = parse(args.path, args.begin, end)
    for width in args.widths:
        print(json.dumps(report(refs, hits, width, args.capacity, args.bandwidth)))


if __name__ == "__main__":
    main()
