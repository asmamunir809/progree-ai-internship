"""
Task 3: Heuristic Graph Pathfinding Agent Search Engine
Algorithms : Dijkstra and A* (Manhattan heuristic) on a 4-direction grid maze
Metrics    : path length (steps), runtime (ms), expanded nodes
Outputs    : results.csv, comparison.png, path_visualization.png
Needs      : pip install numpy matplotlib
"""
import csv
import heapq
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def make_grid(n, density, seed):
    """n x n grid. 0 = free cell, 1 = obstacle. Start and goal are always free."""
    rng = random.Random(seed)
    grid = np.zeros((n, n), dtype=int)
    for r in range(n):
        for c in range(n):
            if rng.random() < density:
                grid[r][c] = 1
    grid[0][0] = 0
    grid[n - 1][n - 1] = 0
    return grid


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def search(grid, start, goal, use_heuristic):
    """One function for both: A* if use_heuristic=True, else Dijkstra."""
    n = len(grid)
    t0 = time.perf_counter()
    open_heap = [(0, start)]
    g_cost = {start: 0}
    parent = {start: None}
    closed = set()
    expanded_order = []

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded_order.append(cur)
        if cur == goal:
            break
        for dr, dc in MOVES:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] == 0:
                nxt = (nr, nc)
                new_g = g_cost[cur] + 1
                if new_g < g_cost.get(nxt, float("inf")):
                    g_cost[nxt] = new_g
                    parent[nxt] = cur
                    h = manhattan(nxt, goal) if use_heuristic else 0
                    heapq.heappush(open_heap, (new_g + h, nxt))

    runtime_ms = (time.perf_counter() - t0) * 1000
    if goal not in parent:
        return None, len(expanded_order), runtime_ms, expanded_order
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1], len(expanded_order), runtime_ms, expanded_order


def solvable_grid(n, density, seed):
    """Keep trying seeds until a path exists."""
    while True:
        grid = make_grid(n, density, seed)
        path, *_ = search(grid, (0, 0), (n - 1, n - 1), True)
        if path:
            return grid, seed
        seed += 1000


def draw(grid, expanded, path, title, ax):
    img = np.ones(grid.shape + (3,))
    img[grid == 1] = [0, 0, 0]                 # obstacles = black
    for r, c in expanded:
        img[r][c] = [0.8, 0.8, 0.8]            # expanded = light grey
    ax.imshow(img)
    if path:
        ys, xs = zip(*path)
        ax.plot(xs, ys, color="black", linewidth=1.5)   # path = black line
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


if __name__ == "__main__":
    sizes = [10, 30, 50, 100]
    densities = [0.1, 0.2, 0.3]
    rows = []

    for n in sizes:
        for d in densities:
            grid, seed = solvable_grid(n, d, seed=42)
            start, goal = (0, 0), (n - 1, n - 1)
            for name, h in [("Dijkstra", False), ("A*", True)]:
                # run 5 times and average runtime for a steadier number
                times = []
                for _ in range(5):
                    path, exp, ms, _ = search(grid, start, goal, h)
                    times.append(ms)
                rows.append([n, d, name, len(path) - 1, exp, round(sum(times) / 5, 3)])
            print(f"done {n}x{n}, density {d}")

    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grid_size", "obstacle_density", "algorithm", "steps", "expanded_nodes", "runtime_ms"])
        w.writerows(rows)
    print("\nSaved results.csv")
    print("grid  dens  algorithm   steps  expanded  runtime_ms")
    for r in rows:
        print(f"{r[0]:>4}  {r[1]:<4}  {r[2]:<10}  {r[3]:>5}  {r[4]:>8}  {r[5]:>10}")

    # Path visualization (50x50, density 0.2)
    grid, _ = solvable_grid(50, 0.2, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, h) in zip(axes, [("Dijkstra", False), ("A*", True)]):
        path, exp, ms, order = search(grid, (0, 0), (49, 49), h)
        draw(grid, order, path, f"{name}: {len(path) - 1} steps, {exp} nodes expanded", ax)
    plt.suptitle("Black = obstacle, Grey = expanded nodes, Line = final path")
    plt.tight_layout()
    plt.savefig("path_visualization.png", dpi=150)

    # Comparison chart (expanded nodes, density 0.2)
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [str(n) + "x" + str(n) for n in sizes]
    dj = [r[4] for r in rows if r[1] == 0.2 and r[2] == "Dijkstra"]
    a = [r[4] for r in rows if r[1] == 0.2 and r[2] == "A*"]
    x = np.arange(len(sizes))
    ax.bar(x - 0.2, dj, 0.4, label="Dijkstra", color="white", edgecolor="black", hatch="//")
    ax.bar(x + 0.2, a, 0.4, label="A*", color="black")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Expanded nodes"); ax.set_title("Expanded nodes (density 0.2)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("comparison.png", dpi=150)
    print("Saved path_visualization.png and comparison.png")
