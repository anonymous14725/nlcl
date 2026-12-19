"""Knowledge graph: entities, links, and adjacency queries over the state."""
from __future__ import annotations


class KnowledgeGraph:
    def __init__(self, state=None):
        self.state = state

    def nodes(self) -> list[dict]:
        if self.state is None:
            return []
        return [{"id": e.id, "name": e.name, "domain": e.domain, "kind": e.kind,
                 "props": len(e.props)} for e in self.state.entities.values()]

    def edges(self) -> list[dict]:
        if self.state is None:
            return []
        return [{"src": l.src, "dst": l.dst, "via": l.via}
                for l in self.state.links.values()]

    def neighbours(self, name: str) -> list[str]:
        st = self.state
        if st is None:
            return []
        ent = st.resolve(name)
        if ent is None:
            return []
        out = []
        for l in st.links.values():
            if l.src == ent.id:
                out.append(st.entities[l.dst].name if l.dst in st.entities else l.dst)
            elif l.dst == ent.id:
                out.append(st.entities[l.src].name if l.src in st.entities else l.src)
        return out

    def stats(self) -> dict:
        return {"nodes": len(self.nodes()), "edges": len(self.edges())}
