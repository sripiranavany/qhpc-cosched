"""Discrete-event simulator for co-scheduling hybrid variational (VQE/QAOA-style)
jobs with background batch jobs on a shared HPC partition.

Tests the analytical co-scheduling model of Raj et al. (FGCS 2027, Sec. 5.3.4):
    T_sim = N (t_c + t_q),  I_sim = N t_q
    T_int = N (t_c + t_q + s), I_int ~ 0
    interleave  <=>  t_q > s   (s: constant release/re-acquire overhead)

The cluster runs EASY backfilling (FCFS + one reservation for the blocked head
job) with extra reservations for high-priority hybrid requests.  Background
jobs carry user runtime estimates rounded up to whole minutes, as Slurm time
limits are.

Co-scheduling policies for the hybrid jobs:
  SIM   : hold classical nodes for the whole job (Raj "simultaneous").
  INT   : release nodes during every quantum phase; re-enter the queue as a
          normal-priority request when results return (Raj "interleaved").
  INTP  : like INT, but the re-acquire request gets top priority and a
          reservation (it still cannot preempt jobs that took the nodes).
  LEASE : release nodes, but immediately place a top-priority reservation at
          the expected return time  now + t_q_hat, so only backfill jobs whose
          estimate fits in the gap may borrow the nodes.

Only the standard library is used, so runs are reproducible from a seed.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

POLICIES = ("SIM", "INT", "INTP", "LEASE")


@dataclass
class Req:
    rid: int
    kind: str  # "bg" or "hyb"
    nodes: int
    est: float  # runtime estimate used by the scheduler
    prio: int  # 0 = high (reserving), 1 = normal
    submit: float
    eligible: float
    runtime: float = 0.0  # actual runtime (bg only)
    owner: int = -1  # hybrid job index (hyb only)
    resv_from: float | None = None  # LEASE: protect nodes from this time on


@dataclass
class Running:
    req: Req
    nodes: list
    start: float
    end_est: float


@dataclass
class Hybrid:
    idx: int
    tc: list
    tq: list
    it: int = 0
    first_start: float | None = None
    finish: float | None = None
    nodes: list = field(default_factory=list)
    held: bool = False
    pending: Req | None = None  # outstanding (re)acquire request
    q_returned: bool = True
    alloc_time: float = 0.0
    release_time: float = 0.0
    lent_snapshot: dict = field(default_factory=dict)
    lent_used: float = 0.0  # bg node-seconds on released nodes during quantum phases
    held_idle: float = 0.0  # allocated-but-idle node-seconds
    reacq_waits: list = field(default_factory=list)


class Sim:
    def __init__(self, policy, rho, mu_q, seed, *, C=64, H=2, nc=8, N=50,
                 mu_c=1.0, sigma_c=0.3, sigma_q=0.5, s0=0.2,
                 warm=36 * 3600.0, depth=40, est_granularity=60.0,
                 bg_median=600.0, bg_sigma=1.5, bg_cap=8 * 3600.0):
        assert policy in POLICIES
        self.policy, self.rho, self.mu_q, self.seed = policy, rho, mu_q, seed
        self.C, self.H, self.nc, self.N = C, H, nc, N
        self.mu_c, self.s0, self.warm, self.depth = mu_c, s0, warm, depth
        self.gran = est_granularity
        self.bg_median, self.bg_sigma, self.bg_cap = bg_median, bg_sigma, bg_cap

        # Separate RNG streams -> common random numbers across policies.
        self.rng_bg = random.Random(f"bg-{seed}")
        rng_h = random.Random(f"hyb-{seed}")

        def lognorm_mean(r, mean, sigma):
            mu = math.log(mean) - sigma * sigma / 2
            return r.lognormvariate(mu, sigma)

        # Pre-draw hybrid phase durations so every policy sees identical work.
        self.hyb = []
        for h in range(H):
            tc = [lognorm_mean(rng_h, mu_c, sigma_c) for _ in range(N)]
            tq = [lognorm_mean(rng_h, mu_q, sigma_q) for _ in range(N)]
            self.hyb.append(Hybrid(h, tc, tq))
        self.est_c = 2.0 * mu_c + s0  # estimate for one classical phase

        # Background arrival rate for target offered load on the non-hybrid share.
        sizes, probs = (1, 2, 4, 8, 16), (0.40, 0.20, 0.20, 0.15, 0.05)
        self.sizes, self.cum = sizes, []
        acc = 0.0
        for p in probs:
            acc += p
            self.cum.append(acc)
        mean_size = sum(s * p for s, p in zip(sizes, probs))
        mean_rt = self._mean_bg_runtime()
        cap_nodes = C - H * nc
        self.lam = rho * cap_nodes / (mean_size * mean_rt)

        self.t = 0.0
        self.ev = []
        self.seq = 0
        self.free = list(range(C))  # LIFO stack of free node ids
        self.running: dict[int, Running] = {}
        self.queue: list[Req] = []
        self.nrid = 0
        # per-node background busy accounting
        self.bg_acc = [0.0] * C
        self.bg_since: list[float | None] = [None] * C
        self.bg_waits = []
        self.done = 0

    # ------------------------------------------------------------------ utils
    def _mean_bg_runtime(self, n=200000):
        r = random.Random(12345)
        mu = math.log(self.bg_median)
        return sum(min(r.lognormvariate(mu, self.bg_sigma), self.bg_cap)
                   for _ in range(n)) / n

    def push(self, t, kind, data=None):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, data))

    def new_req(self, **kw):
        self.nrid += 1
        return Req(rid=self.nrid, **kw)

    def bg_cum(self, n):
        s = self.bg_since[n]
        return self.bg_acc[n] + (self.t - s if s is not None else 0.0)

    # ------------------------------------------------------------- scheduler
    def _deltas(self):
        # An allocation that overran its estimate is re-estimated conservatively
        # (another full estimate), never treated as already finished.
        now = self.t
        return [(r.end_est if r.end_est > now else now + r.req.est, len(r.nodes))
                for r in self.running.values()]

    @staticmethod
    def _min_free(free_now, deltas, a, b):
        cur = free_now
        m = None
        for t, d in deltas:  # deltas sorted by time
            if t <= a:
                cur += d
            elif t < b:
                if m is None:
                    m = cur
                cur += d
                m = min(m, cur)
            else:
                break
        return cur if m is None else min(m, cur)

    def _earliest(self, free_now, deltas, k, dur, tmin):
        cands = [tmin] + [t for t, d in deltas if t > tmin and d > 0]
        for c in cands:
            if self._min_free(free_now, deltas, c, c + dur) >= k:
                return c
        return deltas[-1][0] if deltas else tmin

    def schedule(self):
        now = self.t
        deltas = sorted(self._deltas())
        free_now = len(self.free)
        self.queue.sort(key=lambda r: (r.prio, r.submit, r.rid))
        head_reserved = False
        started = []
        for req in self.queue[: self.depth]:
            k, est = req.nodes, req.est
            if req.eligible <= now and k <= free_now and \
                    self._min_free(free_now, deltas, now, now + est) >= k:
                started.append(req)
                free_now -= k
                deltas.append((now + est, k))
                deltas.sort()
                continue
            if req.prio == 0 or not head_reserved:
                t0 = req.resv_from if req.resv_from is not None else req.eligible
                ts = self._earliest(free_now, deltas, k, est, max(now, t0))
                deltas.append((ts, -k))
                deltas.append((ts + est, k))
                deltas.sort()
                if req.prio == 1:
                    head_reserved = True
        for req in started:
            self.queue.remove(req)
            self._start(req)

    def _alloc(self, k):
        nodes = [self.free.pop() for _ in range(k)]
        return nodes

    def _start(self, req):
        nodes = self._alloc(req.nodes)
        if req.kind == "bg":
            for n in nodes:
                self.bg_since[n] = self.t
            self.running[req.rid] = Running(req, nodes, self.t, self.t + req.est)
            if req.submit >= self.warm:
                self.bg_waits.append(self.t - req.submit)
            self.push(self.t + req.runtime, "bg_end", req.rid)
        else:
            h = self.hyb[req.owner]
            h.pending = None
            h.nodes = nodes
            h.held = True
            h.alloc_time = self.t
            est = req.est
            if self.policy in ("SIM", "LEASE"):
                # SIM holds nodes for the whole job.  LEASE: the campaign's
                # nodes stay leased to it for its lifetime; they are only lent
                # out during explicit lend windows (quantum phases), so the
                # scheduler must not plan other jobs onto them.
                est = 2.0 * self.N * (self.mu_c + self.mu_q)
            self.running[req.rid] = Running(req, nodes, self.t, self.t + est)
            h.rid = req.rid
            if h.first_start is None:
                h.first_start = self.t
                self.push(self.t + h.tc[0], "c_done", h.idx)
            else:
                h.reacq_waits.append(self.t - h.release_time)
                if h.q_returned:
                    self.push(self.t + self.s0 + h.tc[h.it], "c_done", h.idx)

    def _release(self, rid):
        run = self.running.pop(rid)
        for n in run.nodes:
            if self.bg_since[n] is not None:
                self.bg_acc[n] += self.t - self.bg_since[n]
                self.bg_since[n] = None
            self.free.append(n)
        return run

    # ---------------------------------------------------------------- events
    def on_bg_arrive(self, _):
        r = self.rng_bg
        u = r.random()
        size = next(s for s, c in zip(self.sizes, self.cum) if u <= c)
        rt = min(r.lognormvariate(math.log(self.bg_median), self.bg_sigma), self.bg_cap)
        est = math.ceil(rt * r.uniform(1.0, 3.0) / self.gran) * self.gran
        req = self.new_req(kind="bg", nodes=size, est=est, prio=1,
                           submit=self.t, eligible=self.t, runtime=rt)
        self.queue.append(req)
        self.push(self.t + r.expovariate(self.lam), "bg_arrive")

    def on_bg_end(self, rid):
        self._release(rid)

    def on_hyb_submit(self, idx):
        # Advance reservation for the campaign start (identical for every
        # policy, so all policies see the same cluster state at t = warm).
        h = self.hyb[idx]
        req = self.new_req(kind="hyb", nodes=self.nc, est=self.est_c, prio=0,
                           submit=self.t, eligible=self.warm, owner=idx,
                           resv_from=self.warm)
        h.pending = req
        self.queue.append(req)

    def on_c_done(self, idx):
        h = self.hyb[idx]
        tq = h.tq[h.it]
        h.q_returned = False
        if self.policy == "SIM":
            h.held_idle += self.nc * tq
        else:
            run = self._release(h.rid)
            h.held = False
            h.release_time = self.t
            h.lent_snapshot = {n: self.bg_cum(n) for n in run.nodes}
            if self.policy == "LEASE":
                # Lease: start only after results return (eligible=inf), but
                # protect the nodes from the expected return time onward.
                req = self.new_req(kind="hyb", nodes=self.nc, est=self.est_c,
                                   prio=0, submit=self.t, eligible=math.inf,
                                   owner=idx, resv_from=self.t + self.mu_q)
                h.pending = req
                self.queue.append(req)
        self.push(self.t + tq, "q_return", idx)

    def on_q_return(self, idx):
        h = self.hyb[idx]
        h.q_returned = True
        if self.policy != "SIM":
            h.lent_used += sum(self.bg_cum(n) - c0 for n, c0 in h.lent_snapshot.items())
        h.it += 1
        if h.it == self.N:
            h.finish = self.t
            if h.held:
                self._release(h.rid)
                h.held = False
            if h.pending is not None:  # LEASE request still queued
                self.queue.remove(h.pending)
                h.pending = None
            self.done += 1
            return
        if self.policy == "SIM":
            self.push(self.t + h.tc[h.it], "c_done", idx)
        elif self.policy in ("INT", "INTP"):
            req = self.new_req(kind="hyb", nodes=self.nc, est=self.est_c,
                               prio=1 if self.policy == "INT" else 0,
                               submit=self.t, eligible=self.t, owner=idx)
            h.pending = req
            self.queue.append(req)
        else:  # LEASE: request becomes startable now that results are back
            h.pending.eligible = self.t

    # ------------------------------------------------------------------ run
    def run(self):
        self.push(0.0, "bg_arrive")
        for i in range(self.H):
            self.push(0.0, "hyb_submit", i)
        self.push(self.warm, "tick")
        handlers = {"bg_arrive": self.on_bg_arrive, "bg_end": self.on_bg_end,
                    "hyb_submit": self.on_hyb_submit, "c_done": self.on_c_done,
                    "q_return": self.on_q_return,
                    "tick": lambda _: None}
        while self.ev and self.done < self.H:
            t, _, kind, data = heapq.heappop(self.ev)
            self.t = t
            handlers[kind](data)
            # batch simultaneous events before scheduling
            if self.ev and self.ev[0][0] == t:
                continue
            self.schedule()
        return self.metrics()

    def metrics(self):
        out = []
        for h in self.hyb:
            work = sum(h.tc) + sum(h.tq)
            T = h.finish - h.first_start
            out.append(dict(
                policy=self.policy, rho=self.rho, mu_q=self.mu_q, seed=self.seed,
                job=h.idx, T=T, T_ideal=work,
                s_eff=(T - work) / self.N,  # realized overhead per iteration
                u=h.lent_used / (self.nc * self.N),  # reclaimed s per node per iter
                tq_mean=sum(h.tq) / self.N,
                idle=h.held_idle / (self.nc * self.N),
                wait_mean=(sum(h.reacq_waits) / len(h.reacq_waits)) if h.reacq_waits else 0.0,
                wait_p95=(sorted(h.reacq_waits)[int(0.95 * (len(h.reacq_waits) - 1))]
                          if h.reacq_waits else 0.0),
                bg_wait=(sum(self.bg_waits) / len(self.bg_waits)) if self.bg_waits else 0.0,
            ))
        return out


if __name__ == "__main__":
    import sys
    pol = sys.argv[1] if len(sys.argv) > 1 else "INT"
    for m in Sim(pol, 0.8, 10.0, 1).run():
        print(m)
