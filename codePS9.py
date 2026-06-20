"""
===========================================================================
BITS Pilani – WILPD | MTech AI & ML | S2_2025-2026
Course: AIMLCZG557 / AECLZG557
Assignment 1 – PS9: City Surveillance Agent
===========================================================================

Problem:
    A surveillance drone must patrol every lane (edge) between tourist
    landmarks in Chennai exactly once (nodes may be revisited).  The
    algorithm used is Greedy Best-First Search (GBFS) guided by a
    heuristic that estimates how many unvisited edges remain reachable
    from a candidate next node.

Deliverables produced:
    - inputPS9.txt  : starting node (read by this script)
    - outputPS9.txt : intermediate + final patrol path

Author(s): [Group members – fill in before submission]
===========================================================================
"""

import sys
import time
import tracemalloc
from collections import defaultdict


# ---------------------------------------------------------------------------
# 1.  Graph Definition
# ---------------------------------------------------------------------------

class Graph:
    """
    Undirected weighted graph stored as an adjacency list.
    Each edge is represented as a tuple (neighbour, weight).
    """

    def __init__(self):
        # { node_name : [(neighbour, weight), ...] }
        self._adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._nodes: set[str] = set()

    # ------------------------------------------------------------------
    def add_node(self, name: str) -> None:
        """Register a node even if it has no edges yet."""
        if not name:
            raise ValueError("Node name must be a non-empty string.")
        self._nodes.add(name)

    # ------------------------------------------------------------------
    def add_edge(self, u: str, v: str, weight: int = 1) -> None:
        """
        Add an undirected edge between u and v with the given weight.
        Raises ValueError for invalid inputs.
        """
        if not u or not v:
            raise ValueError("Edge endpoints must be non-empty strings.")
        if u == v:
            raise ValueError(f"Self-loops are not allowed: ({u}).")
        if weight <= 0:
            raise ValueError(f"Edge weight must be positive; got {weight}.")

        self._nodes.add(u)
        self._nodes.add(v)
        self._adj[u].append((v, weight))
        self._adj[v].append((u, weight))

    # ------------------------------------------------------------------
    def neighbours(self, node: str) -> list[tuple[str, int]]:
        """Return list of (neighbour, weight) for the given node."""
        if node not in self._nodes:
            raise KeyError(f"Node '{node}' does not exist in the graph.")
        return list(self._adj[node])

    # ------------------------------------------------------------------
    def all_edges(self) -> set[frozenset]:
        """
        Return the set of all undirected edges as frozensets so that
        {u, v} == {v, u}.
        """
        edges = set()
        for u in self._adj:
            for v, _ in self._adj[u]:
                edges.add(frozenset({u, v}))
        return edges

    # ------------------------------------------------------------------
    def nodes(self) -> set[str]:
        return set(self._nodes)

    # ------------------------------------------------------------------
    def __str__(self) -> str:
        lines = ["Graph adjacency list:"]
        for node in sorted(self._nodes):
            nbrs = ", ".join(
                f"{v}(w={w})" for v, w in sorted(self._adj[node])
            )
            lines.append(f"  {node} -> [{nbrs}]")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2.  Priority Queue (Min-Heap) – used internally by GBFS
# ---------------------------------------------------------------------------

class MinHeap:
    """
    A simple min-heap (priority queue) implemented from scratch.
    Each element is a (priority, item) tuple.
    """

    def __init__(self):
        self._data: list[tuple] = []

    def _parent(self, i: int) -> int:
        return (i - 1) // 2

    def _left(self, i: int) -> int:
        return 2 * i + 1

    def _right(self, i: int) -> int:
        return 2 * i + 2

    def _swap(self, i: int, j: int) -> None:
        self._data[i], self._data[j] = self._data[j], self._data[i]

    def _sift_up(self, i: int) -> None:
        while i > 0:
            p = self._parent(i)
            if self._data[p][0] > self._data[i][0]:
                self._swap(i, p)
                i = p
            else:
                break

    def _sift_down(self, i: int) -> None:
        n = len(self._data)
        while True:
            smallest = i
            l, r = self._left(i), self._right(i)
            if l < n and self._data[l][0] < self._data[smallest][0]:
                smallest = l
            if r < n and self._data[r][0] < self._data[smallest][0]:
                smallest = r
            if smallest != i:
                self._swap(i, smallest)
                i = smallest
            else:
                break

    def push(self, priority: float, item) -> None:
        """Insert an item with the given priority."""
        if not isinstance(priority, (int, float)):
            raise TypeError("Priority must be a numeric value.")
        self._data.append((priority, item))
        self._sift_up(len(self._data) - 1)

    def pop(self) -> tuple:
        """Remove and return (priority, item) with the smallest priority."""
        if self.is_empty():
            raise IndexError("Cannot pop from an empty heap.")
        self._swap(0, len(self._data) - 1)
        priority, item = self._data.pop()
        if self._data:
            self._sift_down(0)
        return priority, item

    def peek(self) -> tuple:
        """Return (priority, item) with the smallest priority without removing it."""
        if self.is_empty():
            raise IndexError("Cannot peek into an empty heap.")
        return self._data[0]

    def is_empty(self) -> bool:
        return len(self._data) == 0

    def size(self) -> int:
        return len(self._data)

    def __str__(self) -> str:
        return f"MinHeap(size={self.size()}, top={self._data[0] if self._data else 'empty'})"


# ---------------------------------------------------------------------------
# 3.  Heuristic Function
# ---------------------------------------------------------------------------

def heuristic(node: str, unvisited_edges: set[frozenset], graph: Graph) -> int:
    """
    Heuristic h(n):
        Counts the number of UNVISITED edges that are NOT incident
        to the candidate node 'n'.  A lower value means the node is a
        better choice because more unvisited edges are reachable from it
        directly.

    Rationale:
        In the Chinese Postman / Eulerian-path context we want to stay
        close to parts of the graph that still have uncovered lanes.
        Nodes that are incident to many remaining unvisited edges are
        preferred (greedy), so we minimise the count of edges NOT
        adjacent to 'n'.

    This is admissible in spirit: it never overestimates the number
    of edges we still need to traverse from a given position, because
    every unvisited edge not adjacent to n must be reached by at least
    one additional move.
    """
    incident = set()
    for v, _ in graph.neighbours(node):
        incident.add(frozenset({node, v}))

    # edges that are unvisited AND not directly accessible from 'node'
    non_incident_unvisited = unvisited_edges - incident
    return len(non_incident_unvisited)


# ---------------------------------------------------------------------------
# 4.  Greedy Best-First Search (GBFS)
# ---------------------------------------------------------------------------

def greedy_best_first_search(graph: Graph, start: str) -> list[str]:
    """
    Traverse every edge in 'graph' at least once, starting from 'start',
    using Greedy Best-First Search guided by the heuristic above.

    Strategy
    --------
    State  = (current_node, frozenset_of_unvisited_edges)
    Open   = MinHeap ordered by h(current_node, unvisited_edges)
    At each step the neighbour with the lowest heuristic value is
    chosen; if that edge is still unvisited it is marked visited.

    The search continues until all edges have been visited.

    Returns
    -------
    List of node names representing the drone's patrol path.
    """
    if start not in graph.nodes():
        raise ValueError(f"Start node '{start}' not found in the graph.")

    all_edges = graph.all_edges()
    if not all_edges:
        raise ValueError("The graph has no edges to traverse.")

    unvisited_edges: set[frozenset] = set(all_edges)
    path: list[str] = [start]
    current = start
    visited_edge_log: list[str] = []   # for detailed output

    # We use an iterative greedy loop; the heap selects the best neighbour
    # at each node.
    iteration = 0
    max_iterations = len(all_edges) * len(graph.nodes()) * 10  # safety cap

    while unvisited_edges and iteration < max_iterations:
        iteration += 1
        neighbours = graph.neighbours(current)

        if not neighbours:
            # Dead end – should not occur in a connected graph
            raise RuntimeError(
                f"Dead end reached at '{current}' with unvisited edges remaining."
            )

        # Build a min-heap of (h_value, neighbour) for the current position
        heap = MinHeap()
        for neighbour, weight in neighbours:
            edge = frozenset({current, neighbour})
            # Prioritise unvisited edges: give them a large negative bonus
            # so they always beat revisiting an already-covered edge.
            unvisited_bonus = 0 if edge in unvisited_edges else len(all_edges) + 1
            h = heuristic(neighbour, unvisited_edges, graph) + unvisited_bonus
            heap.push(h, neighbour)

        # Pick the neighbour with the lowest heuristic score
        _, best_next = heap.pop()

        edge_taken = frozenset({current, best_next})
        edge_label = f"{current} -> {best_next}"

        if edge_taken in unvisited_edges:
            unvisited_edges.discard(edge_taken)
            visited_edge_log.append(f"  [NEW]  {edge_label}")
        else:
            visited_edge_log.append(f"  [RE-TRAVERSE] {edge_label}")

        path.append(best_next)
        current = best_next

    if unvisited_edges:
        raise RuntimeError(
            "GBFS could not cover all edges. "
            "Check if the graph is connected and try a different start node."
        )

    return path, visited_edge_log


# ---------------------------------------------------------------------------
# 5.  Input / Output Helpers
# ---------------------------------------------------------------------------

def print_console_report(
    graph: Graph,
    start: str,
    path: list[str],
    edge_log: list[str],
    elapsed_sec: float,
    peak_kb: float,
) -> None:
    """Pretty-print the full patrol report to the terminal."""
    W = 70
    SEP  = "=" * W
    THIN = "-" * W

    def _hdr(title: str) -> None:
        print(f"\n{title}")
        print(THIN)

    print(SEP)
    print("  CITY SURVEILLANCE AGENT – GBFS Patrol Report")
    print("  BITS Pilani | AIMLCZG557 / AECLZG557 | Assignment 1 – PS9")
    print(SEP)

    _hdr("GRAPH SUMMARY")
    print(f"  Nodes  : {len(graph.nodes())}")
    print(f"  Edges  : {len(graph.all_edges())}")
    print(f"  Start  : {start}")

    _hdr("EDGE TRAVERSAL LOG")
    new_count = re_count = 0
    for i, entry in enumerate(edge_log, start=1):
        tag   = "[NEW]" if "[NEW]" in entry else "[RE] "
        label = entry.split("]", 1)[-1].strip()
        print(f"  Step {i:>3}  {tag}  {label}")
        if "[NEW]" in entry:
            new_count += 1
        else:
            re_count += 1

    _hdr(f"PATROL PATH  ({len(path) - 1} moves)")
    line = "  "
    for node in path:
        segment = node + " -> "
        if len(line) + len(segment) > W - 2:
            print(line.rstrip(" ->"))
            line = "    " + segment
        else:
            line += segment
    print(line.rstrip(" ->"))

    _hdr("STATISTICS")
    total_edges = len(graph.all_edges())
    print(f"  Total moves          : {len(path) - 1}")
    print(f"  Edges in graph       : {total_edges}")
    print(f"  Unique edges covered : {new_count}  "
          f"({'ALL' if new_count == total_edges else 'INCOMPLETE'})")
    print(f"  Re-traversals        : {re_count}")

    _hdr("COMPLEXITY  (measured at runtime – not theoretical)")
    print(f"  Time  : {elapsed_sec:.6f} s")
    print(f"  Space : {peak_kb:.3f} KB  (peak heap via tracemalloc)")
    print(SEP)


def read_start_node(filepath: str) -> str:
    """Read the starting node name from the input file."""
    try:
        with open(filepath, "r", encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if l.strip()]
        if not lines:
            raise ValueError(f"Input file '{filepath}' is empty.")
        return lines[0]
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Input file '{filepath}' not found. "
            "Please create the file with the starting node name."
        )


def write_output(filepath: str, path: list[str],
                 edge_log: list[str], elapsed_sec: float,
                 peak_kb: float) -> None:
    """Write the patrol path and complexity info to the output file."""
    separator = "=" * 70

    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(separator + "\n")
        fh.write("  CITY SURVEILLANCE AGENT – GBFS Patrol Report\n")
        fh.write("  BITS Pilani | AIMLCZG557 / AECLZG557 | Assignment 1 – PS9\n")
        fh.write(separator + "\n\n")

        fh.write("EDGE TRAVERSAL LOG (step by step):\n")
        fh.write("-" * 40 + "\n")
        for entry in edge_log:
            fh.write(entry + "\n")
        fh.write("\n")

        fh.write("FINAL PATROL PATH:\n")
        fh.write("-" * 40 + "\n")
        fh.write("  " + " -> ".join(path) + "\n\n")

        fh.write("COMPLEXITY ANALYSIS (measured at runtime):\n")
        fh.write("-" * 40 + "\n")
        fh.write(f"  Time  : {elapsed_sec:.6f} seconds\n")
        fh.write(f"  Space : {peak_kb:.2f} KB (peak heap memory)\n\n")

        fh.write(separator + "\n")
        fh.write("  End of Report\n")
        fh.write(separator + "\n")


# ---------------------------------------------------------------------------
# 6.  Build the Chennai Tourism Graph
# ---------------------------------------------------------------------------

def build_chennai_graph() -> Graph:
    """
    Construct the graph of Chennai tourist landmarks as described in
    the assignment.  Edge weights represent approximate relative
    distances and are used by the heuristic.

    Nodes
    -----
    Marina Beach, Mahabalipuram, Vandalur Zoo,
    Kovalam Beach, Government Museum, Muttukadu

    Edges (from the map image in the problem statement)
    -----
    Marina Beach   – Mahabalipuram
    Mahabalipuram  – Vandalur Zoo
    Mahabalipuram  – Kovalam Beach
    Vandalur Zoo   – Kovalam Beach
    Kovalam Beach  – Government Museum   ← diagonal (was missing)
    Kovalam Beach  – Muttukadu
    Marina Beach   – Government Museum
    Mahabalipuram  – Government Museum
    Government Museum – Muttukadu
    """
    g = Graph()

    # Nodes
    landmarks = [
        "Marina Beach",
        "Mahabalipuram",
        "Vandalur Zoo",
        "Kovalam Beach",
        "Government Museum",
        "Muttukadu",
    ]
    for lm in landmarks:
        g.add_node(lm)

    # Edges (undirected, weight = 1 unless specified)
    edges = [
        ("Marina Beach",       "Mahabalipuram",    1),
        ("Mahabalipuram",      "Vandalur Zoo",     1),
        ("Mahabalipuram",      "Kovalam Beach",    1),
        ("Vandalur Zoo",       "Kovalam Beach",    1),
        ("Kovalam Beach",      "Government Museum",1),
        ("Kovalam Beach",      "Muttukadu",        1),
        ("Marina Beach",       "Government Museum",1),
        ("Mahabalipuram",      "Government Museum",1),
        ("Government Museum",  "Muttukadu",        1),
    ]
    for u, v, w in edges:
        g.add_edge(u, v, w)

    return g


# ---------------------------------------------------------------------------
# 7.  Interactive HTML Animation of the Patrol Route
# ---------------------------------------------------------------------------

def save_patrol_html(graph: Graph, path: list[str], edge_log: list[str],
                     filename: str = "patrolPS9.html") -> None:
    """
    Generate a self-contained interactive HTML file that animates the GBFS
    patrol step by step.  No external libraries needed – open in any browser.

    Controls available in the page:
      - Zoom In / Zoom Out buttons  (also mouse-wheel zoom)
      - Pan by dragging the graph
      - Play / Pause
      - Step Forward / Back
      - Jump to Start / End
      - Click the progress bar to seek to any step
      - Speed: Slow / Normal / Fast
    """
    import json

    # Node pixel positions on a 920 x 650 SVG canvas
    # Layout matches the reference diagram:
    #   top row  : Marina Beach | Mahabalipuram | Vandalur Zoo
    #   middle   : Kovalam Beach (centre-right)
    #   bottom   : Government Museum | Muttukadu
    POS = {
        "Marina Beach":      (160,  90),
        "Mahabalipuram":     (500,  90),
        "Vandalur Zoo":      (800,  90),
        "Kovalam Beach":     (560, 340),
        "Government Museum": (160, 560),
        "Muttukadu":         (560, 560),
    }
    # Label shown below each node – pipe character used as line-break separator
    LABELS = {
        "Marina Beach":      "Marina|Beach",
        "Government Museum": "Gov.|Museum",
        "Mahabalipuram":     "Mahabalipuram",
        "Vandalur Zoo":      "Vandalur|Zoo",
        "Kovalam Beach":     "Kovalam|Beach",
        "Muttukadu":         "Muttukadu",
    }
    # Short abbreviation rendered inside the node circle
    ABBR = {
        "Marina Beach":      "MB",
        "Government Museum": "GM",
        "Mahabalipuram":     "Mah",
        "Vandalur Zoo":      "VZ",
        "Kovalam Beach":     "KB",
        "Muttukadu":         "Mut",
    }

    nodes_data = [
        {
            "id":    n,
            "label": LABELS.get(n, n),
            "abbr":  ABBR.get(n, n[:3]),
            "x":     POS.get(n, (460, 325))[0],
            "y":     POS.get(n, (460, 325))[1],
        }
        for n in sorted(graph.nodes())
    ]

    seen: set[tuple] = set()
    edges_data = []
    for edge in graph.all_edges():
        ns = sorted(list(edge))
        k  = tuple(ns)
        if k not in seen:
            seen.add(k)
            edges_data.append({"u": ns[0], "v": ns[1]})

    steps_data = [
        {"u": path[i - 1], "v": path[i], "is_new": "[NEW]" in edge_log[i - 1]}
        for i in range(1, len(path))
    ]

    data_json = json.dumps(
        {"nodes": nodes_data, "edges": edges_data,
         "path": path, "steps": steps_data}
    )

    # ------------------------------------------------------------------
    # HTML template  (uses __D__ as the JSON data placeholder)
    # ------------------------------------------------------------------
    TMPL = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Chennai Surveillance Drone - GBFS Patrol</title>
  <style>
    *{margin:0;padding:0;box-sizing:border-box}
    body{background:#0f0e17;color:#fff;font-family:"Segoe UI",Tahoma,sans-serif;
         min-height:100vh;display:flex;flex-direction:column;align-items:center;
         padding-bottom:30px;gap:8px}
    header{padding:18px 0 4px;text-align:center}
    h1{font-size:1.35rem;color:#a8ff3e;letter-spacing:.3px}
    h2{font-size:.82rem;color:#666;margin-top:5px;font-weight:normal}
    #panel{background:#1a1a2e;border:1px solid #2a2a4a;border-radius:10px;
           padding:10px 20px;text-align:center;width:700px}
    #ctr{font-size:.95rem;color:#bbb;margin-bottom:5px}
    #pw{width:100%;height:8px;background:#2a2a4a;border-radius:4px;
        margin:5px 0;cursor:pointer}
    #pf{height:8px;background:#a8ff3e;border-radius:4px;width:0%;
        transition:width .12s}
    #es{font-size:.88rem;min-height:1.3em;color:#888}
    #wrap{border:1px solid #2a2a4a;border-radius:10px;overflow:hidden;
          background:#0f0e17}
    svg{display:block;cursor:grab;user-select:none}
    svg.pan{cursor:grabbing}
    #ctl{display:flex;gap:8px;align-items:center;background:#1a1a2e;
         border:1px solid #2a2a4a;border-radius:10px;padding:9px 14px;
         flex-wrap:wrap;justify-content:center}
    .cg{display:flex;gap:5px;align-items:center}
    .sp{width:1px;height:26px;background:#333;margin:0 4px}
    .lb{font-size:.78rem;color:#777}
    button{background:#252540;color:#ccc;border:1px solid #44446a;
           border-radius:6px;padding:5px 11px;cursor:pointer;font-size:.82rem;
           transition:all .15s}
    button:hover{background:#3a3a60;color:#fff}
    button.sel{background:#5c5cf7;border-color:#7a7aff;color:#fff}
    #pb{background:#1c4a3a;border-color:#2de1fc;color:#2de1fc;font-weight:bold}
    #pb.off{background:#252540;border-color:#a8ff3e;color:#a8ff3e}
    #leg{display:flex;gap:12px;flex-wrap:wrap;justify-content:center;
         padding:8px 14px;background:#1a1a2e;border:1px solid #2a2a4a;
         border-radius:10px}
    .li{display:flex;align-items:center;gap:5px;font-size:.78rem;color:#bbb}
    .ll{width:20px;height:4px;border-radius:2px}
    .ld{width:12px;height:12px;border-radius:50%;border:1.5px solid #fff}
  </style>
</head>
<body>
<header>
  <h1>Chennai Surveillance Drone &mdash; GBFS Patrol Route</h1>
  <h2>BITS Pilani | AIMLCZG557 / AECLZG557 | Assignment 1 &ndash; PS9</h2>
</header>

<div id="panel">
  <div id="ctr">Step 0 / 0</div>
  <div id="pw" onclick="seek(event)"><div id="pf"></div></div>
  <div id="es">Drone at starting position</div>
</div>

<div id="wrap">
<svg id="sv" width="920" height="650">
<defs>
  <filter id="g1" x="-40%" y="-40%" width="180%" height="180%">
    <feGaussianBlur stdDeviation="3" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  <filter id="g2" x="-60%" y="-60%" width="220%" height="220%">
    <feGaussianBlur stdDeviation="7" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
</defs>
<g id="gg"><g id="eg"></g><g id="ng"></g></g>
</svg>
</div>

<div id="ctl">
  <div class="cg">
    <span class="lb">Zoom:</span>
    <button onclick="zm(1.25)">+ In</button>
    <button onclick="zm(0.8)">- Out</button>
    <button onclick="rv()">Reset View</button>
  </div>
  <div class="sp"></div>
  <div class="cg">
    <button onclick="gs()" title="Jump to start">|&#9664;</button>
    <button onclick="sb()" title="Previous step">&#9664; Prev</button>
    <button id="pb" onclick="tp()">&#9646;&#9646; Pause</button>
    <button onclick="sf()" title="Next step">Next &#9654;</button>
    <button onclick="ge()" title="Jump to end">&#9654;|</button>
  </div>
  <div class="sp"></div>
  <div class="cg">
    <span class="lb">Speed:</span>
    <button id="s1" onclick="ss(2000,'s1')">Slow</button>
    <button id="s2" class="sel" onclick="ss(900,'s2')">Normal</button>
    <button id="s3" onclick="ss(350,'s3')">Fast</button>
  </div>
</div>

<div id="leg">
  <div class="li"><div class="ll" style="background:#a8ff3e;height:5px"></div>Current edge</div>
  <div class="li"><div class="ll" style="background:#2de1fc"></div>Visited (new)</div>
  <div class="li"><div class="ll" style="background:#ff9a3c"></div>Re-traversed</div>
  <div class="li"><div class="ll" style="background:#3d3d5c;opacity:.7"></div>Unvisited</div>
  <div class="li"><div class="ld" style="background:#ff3860"></div>Drone (current)</div>
  <div class="li"><div class="ld" style="background:#5c5cf7"></div>Visited node</div>
  <div class="li"><div class="ld" style="background:#252545"></div>Unvisited node</div>
</div>

<script>
const D=__D__;
const NS="http://www.w3.org/2000/svg";

function ek(u,v){return[u,v].sort().join("|");}

// Precompute per-frame state so rendering is O(1)
const FR=[];
for(let f=0;f<=D.steps.length;f++){
  const vn=new Set(),vr=new Set(),vN=new Set([D.path[0]]);
  for(let i=0;i<f;i++){
    const s=D.steps[i],k=ek(s.u,s.v);
    s.is_new?(vn.add(k),vr.delete(k)):(vr.add(k),vn.delete(k));
    vN.add(s.u);vN.add(s.v);
  }
  FR.push({vn,vr,ce:f>0?ek(D.steps[f-1].u,D.steps[f-1].v):null,cn:D.path[f],vN});
}

const nM={};
D.nodes.forEach(n=>nM[n.id]=n);

function mk(tag,a){
  const e=document.createElementNS(NS,tag);
  Object.entries(a).forEach(([k,v])=>e.setAttribute(k,v));
  return e;
}

const sv=document.getElementById("sv");
const eg_=document.getElementById("eg");
const ng_=document.getElementById("ng");
const gg =document.getElementById("gg");

// Build edge SVG elements
const eEl={};
D.edges.forEach(e=>{
  const k=ek(e.u,e.v),nu=nM[e.u],nv=nM[e.v];
  const l=mk("line",{x1:nu.x,y1:nu.y,x2:nv.x,y2:nv.y,
    stroke:"#3d3d5c","stroke-width":2,"stroke-linecap":"round",opacity:.4});
  eg_.appendChild(l);
  eEl[k]=l;
});

// Build node SVG elements
const nEl={};
D.nodes.forEach(n=>{
  const g=mk("g",{});
  const c=mk("circle",{cx:n.x,cy:n.y,r:24,fill:"#252545",
    stroke:"white","stroke-width":1.5});
  g.appendChild(c);
  // Abbreviation inside circle
  const ab=mk("text",{x:n.x,y:n.y+4,"text-anchor":"middle",fill:"white",
    "font-size":9,"font-family":"Segoe UI,sans-serif","font-weight":"bold"});
  ab.textContent=n.abbr;
  g.appendChild(ab);
  // Full label below circle (pipe = line break)
  n.label.split("|").forEach((ln,i)=>{
    const t=mk("text",{x:n.x,y:n.y+40+i*13,"text-anchor":"middle",fill:"#ccc",
      "font-size":10,"font-family":"Segoe UI,sans-serif"});
    t.textContent=ln;
    g.appendChild(t);
  });
  ng_.appendChild(g);
  nEl[n.id]={c,g};
});

let cf=0,pl=true,sp=900,tmr=null,sc=1,tx=0,ty=0;

function xf(){gg.setAttribute("transform",`translate(${tx},${ty}) scale(${sc})`);}
function zm(f){const cx=460,cy=325;tx=cx+(tx-cx)*f;ty=cy+(ty-cy)*f;sc*=f;xf();}
function rv(){sc=1;tx=0;ty=0;xf();}

// Pan by drag
let pd=false,px=0,py=0,ox=0,oy=0;
sv.addEventListener("mousedown",e=>{pd=true;px=e.clientX;py=e.clientY;ox=tx;oy=ty;sv.classList.add("pan");});
window.addEventListener("mousemove",e=>{if(!pd)return;tx=ox+(e.clientX-px);ty=oy+(e.clientY-py);xf();});
window.addEventListener("mouseup",()=>{pd=false;sv.classList.remove("pan");});

// Wheel zoom toward cursor
sv.addEventListener("wheel",e=>{
  e.preventDefault();
  const f=e.deltaY<0?1.12:.88,r=sv.getBoundingClientRect();
  const mx=e.clientX-r.left,my=e.clientY-r.top;
  tx=mx+(tx-mx)*f;ty=my+(ty-my)*f;sc*=f;xf();
},{passive:false});

function render(f){
  const fr=FR[f];
  // Update edges
  D.edges.forEach(e=>{
    const k=ek(e.u,e.v),el=eEl[k];
    if(k===fr.ce){
      el.setAttribute("stroke","#a8ff3e");el.setAttribute("stroke-width",5);
      el.setAttribute("filter","url(#g1)");el.setAttribute("opacity",1);
    }else if(fr.vn.has(k)){
      el.setAttribute("stroke","#2de1fc");el.setAttribute("stroke-width",3);
      el.removeAttribute("filter");el.setAttribute("opacity",.85);
    }else if(fr.vr.has(k)){
      el.setAttribute("stroke","#ff9a3c");el.setAttribute("stroke-width",2.5);
      el.removeAttribute("filter");el.setAttribute("opacity",.75);
    }else{
      el.setAttribute("stroke","#3d3d5c");el.setAttribute("stroke-width",2);
      el.removeAttribute("filter");el.setAttribute("opacity",.4);
    }
  });
  // Update nodes
  D.nodes.forEach(n=>{
    const el=nEl[n.id];
    if(n.id===fr.cn){
      el.c.setAttribute("fill","#ff3860");el.c.setAttribute("r",28);
      el.c.setAttribute("stroke-width",2.5);el.c.setAttribute("filter","url(#g2)");
    }else if(fr.vN.has(n.id)){
      el.c.setAttribute("fill","#5c5cf7");el.c.setAttribute("r",24);
      el.c.setAttribute("stroke-width",1.5);el.c.removeAttribute("filter");
    }else{
      el.c.setAttribute("fill","#252545");el.c.setAttribute("r",24);
      el.c.setAttribute("stroke-width",1);el.c.removeAttribute("filter");
    }
  });
  // Update HUD
  const tot=D.steps.length;
  document.getElementById("ctr").textContent="Step "+f+" / "+tot;
  document.getElementById("pf").style.width=(tot>0?(f/tot*100):0)+"%";
  const es=document.getElementById("es");
  if(f===0){
    es.style.color="#888";
    es.textContent="Drone at starting position: "+D.path[0];
  }else{
    const s=D.steps[f-1];
    es.style.color=s.is_new?"#a8ff3e":"#ff9a3c";
    es.textContent=s.u+" -> "+s.v+" [ "+(s.is_new?"NEW edge":"RE-TRAVERSE")+" ]";
  }
}

function sf(){cf=cf<FR.length-1?cf+1:0;render(cf);}
function sb(){if(cf>0){cf--;render(cf);}}
function gs(){cf=0;render(0);}
function ge(){cf=FR.length-1;render(cf);}

function tp(){
  pl=!pl;
  const b=document.getElementById("pb");
  if(pl){b.innerHTML="&#9646;&#9646; Pause";b.classList.remove("off");st();}
  else{b.innerHTML="&#9654; Play";b.classList.add("off");stopt();}
}
function st(){stopt();tmr=setInterval(sf,sp);}
function stopt(){if(tmr){clearInterval(tmr);tmr=null;}}
function ss(ms,id){
  sp=ms;
  ["s1","s2","s3"].forEach(x=>document.getElementById(x).classList.remove("sel"));
  document.getElementById(id).classList.add("sel");
  if(pl)st();
}
function seek(e){
  const r=document.getElementById("pw").getBoundingClientRect();
  cf=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*D.steps.length);
  render(cf);
}

render(0);
st();
</script>
</body>
</html>'''

    html = TMPL.replace("__D__", data_json)
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"HTML animation saved -> '{filename}'")


# ---------------------------------------------------------------------------
# 8.  Main Entry Point
# ---------------------------------------------------------------------------

def main():
    import os
    _DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_FILE  = os.path.join(_DIR, "inputPS9.txt")
    OUTPUT_FILE = os.path.join(_DIR, "outputPS9.txt")

    # --- Read starting node ---
    try:
        start_node = read_start_node(INPUT_FILE)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    print(f"Starting node read from '{INPUT_FILE}': {start_node}")

    # --- Build graph ---
    graph = build_chennai_graph()
    print("\n" + str(graph))

    # --- Validate start node ---
    if start_node not in graph.nodes():
        print(f"\n[ERROR] '{start_node}' is not a valid node in the graph.")
        print(f"Valid nodes: {sorted(graph.nodes())}")
        sys.exit(1)

    # --- Run GBFS with memory + time profiling ---
    print(f"\nRunning GBFS from '{start_node}' ...\n")
    tracemalloc.start()
    t_start = time.perf_counter()

    try:
        path, edge_log = greedy_best_first_search(graph, start_node)
    except (ValueError, RuntimeError) as exc:
        print(f"[ERROR] GBFS failed: {exc}")
        tracemalloc.stop()
        sys.exit(1)

    t_end = time.perf_counter()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    elapsed = t_end - t_start
    peak_kb = peak_bytes / 1024.0

    # --- Print to console ---
    print_console_report(graph, start_node, path, edge_log, elapsed, peak_kb)

    # --- Write output file ---
    write_output(OUTPUT_FILE, path, edge_log, elapsed, peak_kb)
    print(f"\nOutput written to '{OUTPUT_FILE}'.")

    # --- Save interactive HTML animation ---
    html_file = os.path.join(_DIR, "patrolPS9.html")
    save_patrol_html(graph, path, edge_log, filename=html_file)


if __name__ == "__main__":
    main()
