"""Entities: a Ward merge tree over the latent grid, or over a window of frames, and cuts of it.

Every 1/8 latent cell is a node. Edges join the 4 neighbours in a frame and, in a window of frames,
each cell to the cell its optical flow lands on in the next frame. Ward linkage merges, again and
again, the pair of neighbouring groups that adds the least within-group variance; the merges form
a tree, and an entity is a node of it. Ward builds groups that a mean and a covariance summarise
well, which is what the transport step consumes; the neighbour constraint stops the chaining that
similarity thresholds suffer from.

The tree is built in two stages. scikit-learn's Ward (compiled) merges the cells into
`fine_regions` small regions; the top of the tree, from those regions to one, is built here
exactly, on the regions' adjacency graph. With no boundary term the two stages give scikit-learn's
full tree (Ward's merge cost depends only on the two groups' sizes and means). The second stage
can multiply each merge cost by how hard the boundary between the two regions is to predict
across (the predictability affinity of affinity.py): cost x (boundary strength / median)^beta.

A cut turns the tree into labels: by number of entities, by merge height, or automatically at the
largest jump in merge cost (persistence), with small entities lifted into their parent.

The outermost ring of cells is left out of the tree and given its inner neighbours' entities: the
encoder's zero padding makes those cells look alike in every frame (see border_cells).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------------------------- graphs

def grid_edges(h: int, w: int, offset: int = 0) -> np.ndarray:
    """(E, 2) cell pairs of the 4-neighbour grid, cells numbered row by row from `offset`: right edges, then down."""
    idx = np.arange(h * w).reshape(h, w) + offset
    right = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)
    down = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)
    return np.concatenate([right, down])


def block_flow(flow: np.ndarray, stride: int) -> np.ndarray:
    """Pixel flow (H, W, 2) as (dx, dy) -> mean displacement of each stride x stride block, in cells, (h, w, 2) as (dy, dx)."""
    H, W = flow.shape[:2]
    h, w = H // stride, W // stride
    b = flow[:h * stride, :w * stride].reshape(h, stride, w, stride, 2).mean((1, 3))
    return np.ascontiguousarray(b[..., ::-1] / stride).astype(np.float32)


def flow_targets(disp: np.ndarray) -> np.ndarray:
    """Cell displacement (h, w, 2) as (dy, dx) -> index of the cell each cell lands on (rounded, kept in the frame)."""
    h, w = disp.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    y2 = np.clip(np.rint(yy + disp[..., 0]).astype(np.int64), 0, h - 1)
    x2 = np.clip(np.rint(xx + disp[..., 1]).astype(np.int64), 0, w - 1)
    return (y2 * w + x2).ravel()


def window_edges(t: int, h: int, w: int, disp: list[np.ndarray] | None = None) -> np.ndarray:
    """(E, 2) edges of a window of t frames: the grid of each frame, plus a link from every cell of frame i to the
    cell its flow lands on in frame i + 1 (disp[i], (h, w, 2) as (dy, dx), in cells). No disp: no time links."""
    n = h * w
    edges = [grid_edges(h, w, i * n) for i in range(t)]
    if disp is not None:
        for i, d in enumerate(disp):
            edges.append(np.stack([np.arange(n) + i * n, flow_targets(d) + (i + 1) * n], 1))
    return np.concatenate(edges)


def border_cells(h: int, w: int, border: int) -> int:
    """Cells to leave out on each side of an h x w grid: `border`, or 0 when the grid is too small to spare them.

    The encoder pads every frame with zeros, so the outermost latent cells all see that black frame and look
    alike whatever the scene: left in, they form an entity of their own, a ring around the frame."""
    return border if border > 0 and min(h, w) > 2 * border + 2 else 0


def pad_border(labels: np.ndarray, b: int) -> np.ndarray:
    """Labels (..., h, w) of the inner grid -> (..., h + 2b, w + 2b): each left-out cell takes its inner neighbour's."""
    if b == 0:
        return labels
    return np.pad(labels, [(0, 0)] * (labels.ndim - 2) + [(b, b), (b, b)], mode="edge")


# ---------------------------------------------------------------------------------------------- tree

@dataclass
class Tree:
    """The top of a merge tree: `fine` gives each cell its region (leaf), `children[i]` are the two nodes merged
    into node m + i (leaves 0..m-1), `heights[i]` the merge's Ward distance (scikit-learn's scale, sqrt(2 cost))."""
    fine: np.ndarray        # (n_cells,) region of each cell
    children: np.ndarray    # (m - 1, 2)
    heights: np.ndarray     # (m - 1,)
    sizes: np.ndarray       # (2m - 1,) cells under each node

    @property
    def m(self) -> int:
        return len(self.sizes) - len(self.children)

    def parents(self) -> np.ndarray:
        """(2m - 1,) the node each node is merged into (-1 for the root)."""
        par = np.full(len(self.sizes), -1, np.int64)
        for i, (a, b) in enumerate(self.children):
            par[a] = par[b] = self.m + i
        return par


def _fine_regions(X: np.ndarray, edges: np.ndarray, m: int) -> np.ndarray:
    """scikit-learn's Ward (with the edges as connectivity) stopped at m regions -> (n,) region labels."""
    from scipy import sparse
    from sklearn.cluster import AgglomerativeClustering

    n = len(X)
    if n <= m:
        return np.arange(n)
    A = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    model = AgglomerativeClustering(n_clusters=m, linkage="ward", connectivity=A)
    # copy=False: cells that are float64 already are not copied (150 MB for a 16-frame window at 480p)
    return model.fit(X.astype(np.float64, copy=False)).labels_.astype(np.int64)


def build_tree(X: np.ndarray, edges: np.ndarray, fine_regions: int = 512, strength: np.ndarray | None = None,
               beta: float = 0.0) -> Tree:
    """Ward tree of the cells X (n, C) on the graph `edges` (E, 2).

    strength: optional (E,) boundary strength of each edge (e.g. the neighbour predictor's error); with beta > 0
    a merge across a boundary that is hard to predict costs more: cost x (mean strength / median strength)^beta.
    """
    fine = _fine_regions(X, edges, fine_regions)
    m = int(fine.max()) + 1
    X = X.astype(np.float64, copy=False)
    n_r = np.bincount(fine, minlength=m).astype(np.float64)
    s_r = np.zeros((m, X.shape[1]))
    np.add.at(s_r, fine, X)
    # region adjacency: boundary edge count and summed strength per region pair
    ra, rb = fine[edges[:, 0]], fine[edges[:, 1]]
    keep = ra != rb
    lo, hi = np.minimum(ra, rb)[keep], np.maximum(ra, rb)[keep]
    st = (strength[keep] if strength is not None else np.ones(keep.sum())).astype(np.float64)
    use_strength = strength is not None and beta != 0
    med = float(np.median(strength)) if use_strength and len(strength) else 1.0
    med = med if med > 0 else 1.0
    key = lo * m + hi
    uk, inv = np.unique(key, return_inverse=True)
    cnt, ssum = np.bincount(inv), np.bincount(inv, weights=st)
    adj: list[dict[int, list[float]]] = [dict() for _ in range(2 * m - 1)]
    for k, c, s in zip(uk, cnt, ssum):
        a, b = int(k // m), int(k % m)
        adj[a][b] = adj[b][a] = [float(c), float(s)]

    sizes = np.zeros(2 * m - 1)
    sums = np.zeros((2 * m - 1, X.shape[1]))
    sizes[:m], sums[:m] = n_r, s_r
    alive = np.zeros(2 * m - 1, bool)
    alive[:m] = True

    def cost(a: int, b: int) -> float:
        d = sums[a] / sizes[a] - sums[b] / sizes[b]
        c = sizes[a] * sizes[b] / (sizes[a] + sizes[b]) * float(d @ d)
        if use_strength:
            cnt_ab, s_ab = adj[a][b]
            c *= (s_ab / cnt_ab / med) ** beta
        return c

    heap = [(cost(a, b), a, b) for a in range(m) for b in adj[a] if a < b]
    heapq.heapify(heap)
    children, heights = [], []
    nxt = m
    while heap and nxt < 2 * m - 1:
        c, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]):
            continue
        u = nxt
        nxt += 1
        alive[a] = alive[b] = False
        alive[u] = True
        sizes[u], sums[u] = sizes[a] + sizes[b], sums[a] + sums[b]
        children.append((a, b))
        heights.append(np.sqrt(2 * max(c, 0.0)))
        for old in (a, b):
            for v, (cv, sv) in adj[old].items():
                if v in (a, b) or not alive[v]:
                    continue
                e = adj[u].setdefault(v, [0.0, 0.0])
                e[0] += cv
                e[1] += sv
            adj[old] = {}
        for v, e in adj[u].items():
            adj[v].pop(a, None)
            adj[v].pop(b, None)
            adj[v][u] = e
            heapq.heappush(heap, (cost(u, v), u, v))
    if nxt < 2 * m - 1:  # a disconnected graph: join what is left, cheapest first, so there is one root
        roots = [int(i) for i in np.flatnonzero(alive)]
        while len(roots) > 1:
            best = min(((cost_free(sums, sizes, a, b), a, b) for i, a in enumerate(roots) for b in roots[i + 1:]))
            c, a, b = best
            u = nxt
            nxt += 1
            sizes[u], sums[u] = sizes[a] + sizes[b], sums[a] + sums[b]
            children.append((a, b))
            heights.append(np.sqrt(2 * c))
            roots = [r for r in roots if r not in (a, b)] + [u]
    return Tree(fine=fine, children=np.array(children, np.int64).reshape(-1, 2), heights=np.array(heights),
                sizes=sizes.astype(np.int64))


def cost_free(sums: np.ndarray, sizes: np.ndarray, a: int, b: int) -> float:
    """Ward cost of merging nodes a and b, ignoring adjacency."""
    d = sums[a] / sizes[a] - sums[b] / sizes[b]
    return float(sizes[a] * sizes[b] / (sizes[a] + sizes[b]) * (d @ d))


# ---------------------------------------------------------------------------------------------- cuts

def _nodes_after(tree: Tree, merges: int) -> list[int]:
    """The nodes that are roots after replaying the first `merges` merges."""
    m = tree.m
    roots = set(range(m))
    for i in range(merges):
        a, b = tree.children[i]
        roots -= {int(a), int(b)}
        roots.add(m + i)
    return sorted(roots)


def _lift(tree: Tree, nodes: list[int], min_size: int) -> list[int]:
    """Replace every node smaller than min_size by its parent (which swallows whatever else the cut had under it)."""
    if min_size <= 0:
        return nodes
    par = tree.parents()
    nodes = set(nodes)
    while len(nodes) > 1:
        small = [x for x in nodes if tree.sizes[x] < min_size]
        if not small:
            break
        x = min(small, key=lambda v: (tree.sizes[v], v))
        p = int(par[x])

        def under(v: int) -> bool:
            while v != -1:
                if v == p:
                    return True
                v = int(par[v])
            return False

        nodes = {v for v in nodes if not under(v)} | {p}
    return sorted(nodes)


def auto_k(tree: Tree, k_max: int = 16) -> int:
    """Number of entities at the largest jump in merge height (the most persistent level), between 2 and k_max."""
    h = np.maximum(tree.heights, 1e-12)
    m = tree.m
    best, best_k = -np.inf, 1
    for k in range(2, min(k_max, m) + 1):
        # k groups exist between merge m - k - 1 (made them) and merge m - k (would join two of them)
        jump = np.log(h[m - k]) - (np.log(h[m - k - 1]) if m - k - 1 >= 0 else np.log(h[0]) - 1.0)
        if jump > best:
            best, best_k = jump, k
    return best_k


def cut(tree: Tree, k: int = 8, min_size: int = 0, height: float = 0.0, k_max: int = 16) -> np.ndarray:
    """Labels (n_cells,) of the entities: k of them (k = 0: automatic, see auto_k), or every merge below `height`
    when it is > 0; then entities under min_size cells are lifted into their parent. Labels are 0..K-1, the
    largest entity first."""
    m = tree.m
    if height > 0:
        merges = int((tree.heights <= height).sum())
    else:
        k = auto_k(tree, k_max) if k <= 0 else k
        merges = m - max(1, min(k, m))
    nodes = _lift(tree, _nodes_after(tree, merges), min_size)
    node_of_leaf = np.empty(2 * m - 1, np.int64)
    # walk down from each chosen node to its leaves
    for lab, v in enumerate(nodes):
        stack = [v]
        while stack:
            x = stack.pop()
            if x < m:
                node_of_leaf[x] = lab
            else:
                stack.extend(tree.children[x - m])
    labels = node_of_leaf[:m][tree.fine]
    order = np.argsort(-np.bincount(labels, minlength=len(nodes)), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels]


# ---------------------------------------------------------------------------------------------- windows

def windows(t: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) of the windows of `size` frames that cover t frames, neighbours sharing `overlap` frames."""
    size = max(1, size)
    overlap = min(max(0, overlap), size - 1)
    step = size - overlap
    return [(s, min(s + size, t)) for s in range(0, max(t - overlap, 1), step)]


def link(prev: np.ndarray, new: np.ndarray, next_id: int, k_new: int | None = None) -> tuple[np.ndarray, int]:
    """Give the entities of a new window the ids of the previous window's entities they overlap most.

    prev: global ids on the shared frames (as labelled by the previous window); new: the new window's local
    labels on the same frames; k_new: how many local labels the new window has in all (an entity may start
    after the shared frames; default: the largest label seen in `new`, plus one). Pairs are matched one to
    one by overlap (Hungarian); a new entity with no overlap gets a fresh id. Returns (map from local label
    to global id, next free id).
    """
    from scipy.optimize import linear_sum_assignment

    k_new = max(int(new.max()) + 1, k_new or 0)
    ids = np.unique(prev)
    M = np.zeros((len(ids), k_new))
    np.add.at(M, (np.searchsorted(ids, prev.ravel()), new.ravel()), 1)
    rows, cols = linear_sum_assignment(-M)
    out = np.full(k_new, -1, np.int64)
    for r, c in zip(rows, cols):
        if M[r, c] > 0:
            out[c] = ids[r]
    for c in range(k_new):
        if out[c] < 0:
            out[c] = next_id
            next_id += 1
    return out, next_id


def stability(labels: np.ndarray, back_disp: list[np.ndarray]) -> float:
    """Share of cells that keep their entity from one frame to the next, following the flow back
    (labels (t, h, w) global ids; back_disp[i] the displacement from frame i + 1 to frame i, in cells)."""
    if len(labels) < 2:
        return 1.0
    same = [float((labels[i].ravel()[flow_targets(back_disp[i])] == labels[i + 1].ravel()).mean())
            for i in range(len(labels) - 1)]
    return float(np.mean(same))
