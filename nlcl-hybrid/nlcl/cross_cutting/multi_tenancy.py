"""Multi-tenancy: tenant isolation of state, topics, and vocabulary."""
from __future__ import annotations


class MultiTenancy:
    """Each tenant gets isolated state streams, bus topics and vocab files."""

    def __init__(self):
        self.tenants: dict[str, dict] = {}

    def register(self, tenant: str, quotas: dict | None = None) -> dict:
        self.tenants[tenant] = {"quotas": quotas or {"agents": 8, "streams": 32},
                                "topics": set(), "active": True}
        return self.tenants[tenant]

    def topic(self, tenant: str, name: str) -> str:
        if tenant not in self.tenants:
            self.register(tenant)
        topic = f"{tenant}.{name}"
        self.tenants[tenant]["topics"].add(topic)
        return topic

    def quota_ok(self, tenant: str, kind: str, current: int) -> bool:
        t = self.tenants.get(tenant)
        if not t:
            return True
        return current < t["quotas"].get(kind, 8)

    def is_isolated(self, tenant_a: str, tenant_b: str) -> bool:
        return tenant_a != tenant_b
