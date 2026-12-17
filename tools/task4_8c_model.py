"""Topology of data readers. The GPU plan alone does not specify the input contract."""
from collections import Counter
from dataclasses import dataclass
from math import inf, prod


@dataclass(frozen=True)
class Layout:
    pp: int
    dp: int
    mp: int
    hosts: int
    policy: str = "ends"
    order: str = "pdt"

    def readers(self):
        """Return (node, shard, rank) per independent full-input read of one DP shard."""
        world = self.pp*self.dp*self.mp
        if min(self.pp,self.dp,self.mp,self.hosts)<1 or world%self.hosts:
            raise ValueError(self)
        if self.order not in ("pdt","dpt") or self.policy not in ("ends","first","rank"):
            raise ValueError(self)
        for p in range(self.pp):
            for d in range(self.dp):
                for t in range(self.mp):
                    if self.policy!="rank" and (t or not (p==0 or (self.policy=="ends" and p==self.pp-1))):
                        continue
                    slot = p*self.dp+d if self.order=="pdt" else d*self.pp+p
                    rank = slot*self.mp+t
                    yield rank//(world//self.hosts),d,rank

    def coefficients(self):
        return tuple(sum(i==h for i,d,r in self.readers())/self.dp for h in range(self.hosts))

    def physical_shares(self):
        return (1/self.hosts,)*self.hosts

    def chunks(self, per_batch, batches):
        """Integer lists also specify exact replicated IDs in a real CPU trial."""
        if per_batch%self.dp:
            raise ValueError("partial shards")
        nodes = [[] for _ in range(self.hosts)]
        for b in range(batches):
            for node,d,_ in self.readers():
                q=per_batch//self.dp
                nodes[node].extend(range(b*per_batch+d*q,b*per_batch+(d+1)*q))
        counts=Counter(k for ks in nodes for k in ks)
        if len(counts)!=per_batch*batches or len(set(counts.values()))!=1:
            raise ValueError("coverage")
        return nodes


def ceiling(capacities, coefficients):
    if len(capacities)!=len(coefficients) or not any(coefficients) or min(capacities)<0 or min(coefficients)<0:
        raise ValueError("invalid host capabilities or routing")
    return min(s/a for s,a in zip(capacities,coefficients) if a>0)


def demands(gpu_rate, coefficients):
    return tuple(gpu_rate*a for a in coefficients)


def matrix():
    # (hosts, cores on A, cores on B, (PP,DP,MP), input contract, rank order)
    rows=[]
    def add(h,a,b,p,policy="ends",order="pdt"):
        item=(h,a,b,*p,policy,order)
        if item in rows:
            raise ValueError(item)
        rows.append(item)
    for a in (1,2):
        for p in [(1,2,1),(1,1,2),(2,1,1)]:
            add(1,a,0,p)
        add(1,a,0,(1,1,2),"rank")
    for a,b in [(1,1),(1,2),(2,1),(2,2)]:
        for p in [(1,2,1),(1,1,2),(2,1,1)]:
            add(2,a,b,p)
        add(2,a,b,(2,1,1),"first")
    for a,b in [(1,1),(2,1)]:
        for p in [(1,4,1),(1,2,2),(1,1,4),(2,2,1),(2,1,2),(4,1,1)]:
            add(2,a,b,p)
        add(2,a,b,(2,2,1),"first")
        add(2,a,b,(2,2,1),"first","dpt")
        add(2,a,b,(1,1,4),"rank")
    return rows
