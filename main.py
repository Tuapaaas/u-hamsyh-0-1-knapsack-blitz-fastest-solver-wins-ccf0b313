"""0/1 Knapsack Blitz solver.

Reads the batch of cases from /input/<id>.in (the only file in /input)
and writes one answer per case to /output/<id>.out. Standard input is
closed and standard output is not read, so all I/O is through files.

Per case we dispatch to the cheapest exact method the case's bounds
allow: DP over capacities, DP over values, meet in the middle, or the
trivial all-fit sum. Zero-value items and items heavier than W can
never help and are dropped up front.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def solve_capacity(items, W):
    """DP over capacities: dp[c] = best value with weight at most c.

    Plain reversed loop with local-variable binding. Benchmarked ~2x
    faster than a slice/map update here: the map version pays for two
    fresh lists and two extra passes per item, while the loop does one
    pass with simple integer ops.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        d = dp
        for c in range(W, w - 1, -1):
            nv = d[c - w] + v
            if nv > d[c]:
                d[c] = nv
    return dp[W]


def solve_value(items, W, total_v):
    """DP over values: dp[v] = least weight achieving value v.

    Same reversed-loop shape as solve_capacity (benchmarked ~2x faster
    than the slice/map version). The final scan runs from the top down
    and stops at the first achievable value, which is usually near
    total_v, instead of scanning the whole table.
    """
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        d = dp
        for c in range(total_v, v - 1, -1):
            nv = d[c - v] + w
            if nv < d[c]:
                d[c] = nv
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _pareto_subsets(part, W):
    """All (weight, value) subset sums of part, Pareto-pruned.

    Result is sorted by weight with strictly increasing values, so a
    binary search finds the best partner for any remaining capacity.
    """
    subs = [(0, 0)]
    for w, v in part:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    subs.sort()
    pruned = []
    best = -1
    for sw, sv in subs:
        if sv > best:
            best = sv
            pruned.append((sw, sv))
    return pruned


def solve_mitm(items, W):
    """Meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _pareto_subsets(items[:half], W)
    right = _pareto_subsets(items[half:], W)
    rw = [p[0] for p in right]
    rv = [p[1] for p in right]
    best = 0
    for sw, sv in left:
        i = bisect_right(rw, W - sw) - 1
        if i >= 0:
            tot = sv + rv[i]
            if tot > best:
                best = tot
    return best


def solve_case(items, W, total_w, total_v):
    """Pick the cheapest exact method for this case and solve it."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    if total_w <= W:
        return total_v
    # Estimated work of each applicable method; pick the smallest.
    cap_cost = n * W if W <= 2000000 else None
    val_cost = n * total_v if total_v <= 2000000 else None
    mitm_cost = (1 << (n // 2 + 1)) if n <= 34 else None
    if cap_cost is not None and (val_cost is None or cap_cost <= val_cost) \
            and (mitm_cost is None or cap_cost <= mitm_cost):
        return solve_capacity(items, W)
    if val_cost is not None and (mitm_cost is None or val_cost <= mitm_cost):
        return solve_value(items, W, total_v)
    return solve_mitm(items, W)


def main():
    names = os.listdir("/input")
    name = names[0]
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = []
        total_w = 0
        total_v = 0
        for _ in range(n):
            w = next(it)
            v = next(it)
            if v > 0 and w <= W:
                items.append((w, v))
                total_w += w
                total_v += v
        out.append(str(solve_case(items, W, total_w, total_v)))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
