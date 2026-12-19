"""Fallback scheduler: Saga topological order + RASER checkpoints (JSON on disk)."""
from __future__ import annotations

import json
from pathlib import Path


class PySagaScheduler:
    def __init__(self, max_parallel: int):
        self.max_parallel = max(max_parallel, 1)

    @staticmethod
    def topo_sort(nodes: list, edges: list) -> list:
        n = len(nodes)
        indegree = [0] * n
        adj: dict[int, list[int]] = {}
        for e in (edges or []):
            a, b = int(e[0]), int(e[1])
            indegree[b] += 1
            adj.setdefault(a, []).append(b)
        from collections import deque
        q = deque(i for i in range(n) if indegree[i] == 0)
        order = []
        while q:
            i = q.popleft()
            order.append(i)
            for c in adj.get(i, []):
                indegree[c] -= 1
                if indegree[c] == 0:
                    q.append(c)
        if len(order) != n:
            raise ValueError("cycle detected in workflow graph")
        return order


class PyRaserRuntime:
    def __init__(self, dir: str, interval_secs: int = 30):
        self.dir = Path(dir)
        self.interval = int(interval_secs)

    def save(self, checkpoint: dict) -> str:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{checkpoint['agent_id']}-{checkpoint['seq']}.ckpt"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(checkpoint), encoding="utf-8")
        tmp.replace(path)
        return str(path)

    def load_latest(self, agent_id: str):
        if not self.dir.exists():
            return None
        best, best_seq = None, -1
        for p in self.dir.glob(f"{agent_id}-*.ckpt"):
            try:
                seq = int(p.stem.split("-")[-1])
                if seq > best_seq:
                    best, best_seq = json.loads(p.read_text(encoding="utf-8")), seq
            except (OSError, ValueError):
                continue
        return best
