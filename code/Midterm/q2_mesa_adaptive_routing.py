"""
ITAI 4370 - Midterm Question 2: Agent-Based Network Modeling using Mesa
Ethan Phan

A small network of router agents and user agents. Users generate packets toward a
destination; routers forward packets along the shortest path, but when a router's buffer
fills up its neighbours notice the congestion and reroute around it. The model is run with
adaptive rerouting on and off to compare congestion dynamics and recovery.
"""
import os
import sys
import io
import heapq
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mesa
from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

log = io.StringIO()
def say(*a):
    print(*a, flush=True); print(*a, file=log)

# ---------------------------------------------------------------- topology: 6 routers, two paths from ingress R0 to egress R5
#   short path (2 hops):  R0 -> R1 -> R5
#   long detour (4 hops): R0 -> R2 -> R3 -> R4 -> R5
LINKS = {0: [1, 2], 1: [0, 5], 2: [0, 3], 3: [2, 4], 4: [3, 5], 5: [1, 4]}
BUFFER = 12                                   # packets a core router can hold
CAPACITY = {0: 12, 5: 12, 1: 4, 2: 4, 3: 4, 4: 4}   # packets forwarded per step (ingress/egress are big, core links are small)
CONGESTED_AT = 0.75                           # a router is "congested" when its buffer is this full


class RouterAgent(Agent):
    def __init__(self, uid, model, neighbours):
        super().__init__(uid, model)
        self.neighbours = neighbours
        self.capacity = CAPACITY[uid]
        self.buffer_size = BUFFER * 3 if uid in (0, 5) else BUFFER
        self.buffer = []
        self.dropped = 0
        self.forwarded = 0

    @property
    def congested(self):
        return len(self.buffer) >= CONGESTED_AT * self.buffer_size

    def receive(self, packet):
        if len(self.buffer) >= self.buffer_size:
            self.dropped += 1
            self.model.dropped += 1
        else:
            self.buffer.append(packet)

    def next_hop(self, dest):
        """Dijkstra over the router graph; congested routers cost extra when adaptive routing is on."""
        if self.unique_id == dest:
            return None
        dist = {self.unique_id: 0}; prev = {}
        pq = [(0, self.unique_id)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e9):
                continue
            for v in LINKS[u]:
                cost = 1
                if self.model.adaptive and self.model.routers[v].congested:
                    cost += 5
                nd = d + cost
                if nd < dist.get(v, 1e9):
                    dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
        node = dest
        while prev.get(node) != self.unique_id:
            node = prev[node]
        return node

    def step(self):
        sent = 0
        remaining = []
        for pkt in self.buffer:
            if sent >= self.capacity:
                remaining.append(pkt); continue
            if pkt['dest'] == self.unique_id:
                pkt['delivered_at'] = self.model.schedule.steps
                self.model.delivered.append(pkt)
            else:
                nh = self.next_hop(pkt['dest'])
                pkt['path'].append(nh)
                self.model.routers[nh].receive(pkt)
            sent += 1
        self.forwarded += sent
        self.buffer = remaining


class UserAgent(Agent):
    """A user attached to a router that sends packets to the egress router at a given rate."""
    def __init__(self, uid, model, home, dest, rate):
        super().__init__(uid, model)
        self.home, self.dest, self.rate = home, dest, rate
        self.sent = 0

    def step(self):
        rate = self.rate * self.model.load_multiplier()
        for _ in range(np.random.poisson(rate)):
            self.sent += 1
            self.model.routers[self.home].receive({'src': self.home, 'dest': self.dest,
                                                  'created_at': self.model.schedule.steps, 'path': [self.home]})


class NetworkModel(Model):
    def __init__(self, n_users=4, base_rate=0.9, adaptive=True, burst=(40, 70, 3.0), seed=42):
        super().__init__()
        np.random.seed(seed); self.random.seed(seed)
        self.adaptive = adaptive
        self.burst = burst                       # (start step, end step, multiplier)
        self.schedule = RandomActivation(self)
        self.routers = {i: RouterAgent(i, self, LINKS[i]) for i in LINKS}
        for r in self.routers.values():
            self.schedule.add(r)
        self.users = [UserAgent(100 + i, self, home=0, dest=5, rate=base_rate) for i in range(n_users)]
        for u in self.users:
            self.schedule.add(u)
        self.delivered, self.dropped = [], 0
        self.datacollector = DataCollector(model_reporters={
            'queue_R1': lambda m: len(m.routers[1].buffer),
            'queue_R3': lambda m: len(m.routers[3].buffer),
            'total_queued': lambda m: sum(len(r.buffer) for r in m.routers.values()),
            'dropped_cum': lambda m: m.dropped,
            'delivered_cum': lambda m: len(m.delivered),
            'via_detour_share': lambda m: m.recent_share_via(3),
            'mean_delay_recent': lambda m: m.recent_delay(),
        })

    def load_multiplier(self):
        s, e, k = self.burst
        return k if s <= self.schedule.steps < e else 1.0

    def recent_share_via(self, router, window=10):
        recent = [p for p in self.delivered if p['delivered_at'] >= self.schedule.steps - window]
        return np.mean([router in p['path'] for p in recent]) if recent else 0.0

    def recent_delay(self, window=10):
        recent = [p for p in self.delivered if p['delivered_at'] >= self.schedule.steps - window]
        return np.mean([p['delivered_at'] - p['created_at'] for p in recent]) if recent else 0.0

    def step(self):
        self.schedule.step()
        self.datacollector.collect(self)


def run(adaptive, steps=150, seed=42):
    m = NetworkModel(adaptive=adaptive, seed=seed)
    for _ in range(steps):
        m.step()
    df = m.datacollector.get_model_vars_dataframe()
    delays = [p['delivered_at'] - p['created_at'] for p in m.delivered]
    return m, df, np.array(delays)

say("Mesa version:", mesa.__version__)
say(f"Topology links: {LINKS}\nCore buffer {BUFFER} packets, forwarding capacity per step {CAPACITY}, 4 users at R0 sending to R5")
say("Traffic burst: steps 40-70 at 3x load\n")
results = {}
for adaptive in (False, True):
    m, df, delays = run(adaptive)
    sent = sum(u.sent for u in m.users)
    results[adaptive] = (m, df, delays)
    say(f"=== {'ADAPTIVE rerouting' if adaptive else 'STATIC shortest-path routing'} ===")
    say(f"Packets sent {sent}, delivered {len(m.delivered)}, dropped {m.dropped} ({m.dropped/sent*100:.1f}%)")
    say(f"Mean delay {delays.mean():.2f} steps, max delay {delays.max()} steps")
    say(f"Packets routed via the long detour (R2-R3-R4): {np.mean([3 in p['path'] for p in m.delivered])*100:.1f}%")
    peak = int(df['total_queued'].idxmax()); say(f"Peak total queue {df['total_queued'].max()} at step {peak}")
    after = df.loc[71:, 'total_queued']
    rec = next((int(i) for i, v in after.items() if v <= 2), None)
    say(f"Queues back to <=2 packets at step {rec}  (burst ended at step 70, recovery took {rec-70 if rec else 'n/a'} steps)\n")
    for i, r in m.routers.items():
        say(f"  R{i}: forwarded {r.forwarded}, dropped {r.dropped}")
    say("")

summary = pd.DataFrame([{
    'Routing': 'Static' if not a else 'Adaptive',
    'Delivered': len(results[a][0].delivered), 'Dropped': results[a][0].dropped,
    'Drop rate %': results[a][0].dropped / sum(u.sent for u in results[a][0].users) * 100,
    'Mean delay (steps)': results[a][2].mean(), 'Max delay': int(results[a][2].max()),
    'Detour share %': np.mean([3 in p['path'] for p in results[a][0].delivered]) * 100,
    'Peak queued': int(results[a][1]['total_queued'].max()),
} for a in (False, True)])
say(summary.round(2).to_string(index=False))

# ---------------------------------------------------------------- repeat over 30 seeds so one lucky run cannot decide the answer
def recovery(df):
    after = df.loc[71:, 'total_queued']
    return next((int(i) - 70 for i, v in after.items() if v <= 2), np.nan)
REP = {}
for a in (False, True):
    rows = []
    for sd in range(30):
        m, df, delays = run(a, seed=sd)
        rows.append({'Drop rate %': m.dropped / sum(u.sent for u in m.users) * 100, 'Mean delay (steps)': delays.mean(),
                     'Peak queued': df['total_queued'].max(), 'Recovery (steps)': recovery(df)})
    REP[a] = pd.DataFrame(rows)
rep_table = pd.DataFrame([{'Routing': 'Adaptive' if a else 'Static', **{k: f"{REP[a][k].mean():.1f} ± {REP[a][k].std():.1f}" for k in REP[a]},
                           'Runs that recovered': f"{REP[a]['Recovery (steps)'].notna().sum()}/30"} for a in (False, True)])
say("\n=== 30 seeds, mean ± standard deviation ==="); say(rep_table.to_string(index=False))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for a, c in ((False, '#e74c3c'), (True, '#2ecc71')):
    df = results[a][1]; lab = 'Adaptive' if a else 'Static'
    axes[0, 0].plot(df.index, df['queue_R1'], color=c, label=f'{lab}: R1 (short path)')
    axes[0, 0].plot(df.index, df['queue_R3'], color=c, linestyle='--', alpha=0.8, label=f'{lab}: R3 (detour)')
    axes[0, 1].plot(df.index, df['dropped_cum'], color=c, label=lab)
    axes[1, 0].plot(df.index, df['mean_delay_recent'], color=c, label=lab)
    axes[1, 1].plot(df.index, df['via_detour_share'] * 100, color=c, label=lab)
for ax in axes.flat:
    ax.axvspan(40, 70, color='orange', alpha=0.15); ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.set_xlabel('Step')
axes[0, 0].set_title('Router buffer occupancy (orange = traffic burst)'); axes[0, 0].set_ylabel('Packets in buffer')
axes[0, 1].set_title('Cumulative dropped packets'); axes[0, 1].set_ylabel('Packets')
axes[1, 0].set_title('Mean delivery delay (10-step window)'); axes[1, 0].set_ylabel('Steps')
axes[1, 1].set_title('Share of delivered packets using the R2-R3-R4 detour'); axes[1, 1].set_ylabel('%')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'q2_mesa_results.png'), dpi=150); plt.close()


def write_section(r: Report):
    r.h2("Question 2: Agent-Based Network Modeling using Mesa")
    r.h3("Approach")
    r.p("I built the network in Mesa with two kinds of agents. <b>Router agents</b> (six, R0 to R5): the four core routers hold a buffer "
        "of 12 packets and forward 4 packets per step, while the ingress R0 and egress R5 are bigger (36-packet buffer, 12 per step) so the "
        "bottleneck is in the core; a packet that arrives at a full buffer is dropped. <b>User agents</b> (four, all attached to R0) generate "
        "Poisson traffic addressed to R5. There are two routes from R0 to R5: a short 2-hop path through R1 and a 4-hop detour through "
        "R2–R3–R4. Each router picks the next hop with Dijkstra's "
        "algorithm. With <i>adaptive routing on</i>, a router whose buffer is more than 75% full adds a penalty of 5 to every link "
        "through it, so its neighbours route around it. With adaptive routing off, everyone always uses the shortest path. To create "
        "congestion I tripled the users' sending rate between steps 40 and 70. Mesa's DataCollector records queue lengths, drops, "
        "delay and the share of packets that took the detour every step.")
    r.h3("Results")
    r.table(summary, floatfmt="{:.2f}")
    r.fig(os.path.join(HERE, 'q2_mesa_results.png'),
          "Figure Q2. Buffer occupancy, cumulative drops, delivery delay and detour usage, static (red) vs adaptive (green). Orange band = burst.")
    r.h3("What the results show")
    s, ad = REP[False].mean(), REP[True].mean()
    r.p("The table above is one run (seed 42). Because one run can mislead, I repeated both policies over 30 seeds:")
    r.table(rep_table)
    r.p(f"Static routing drops {s['Drop rate %']:.1f}% of packets on average, because everything goes through R1. Adaptive routing cuts that to "
        f"{ad['Drop rate %']:.1f}%. The improvement has costs: the average peak backlog is {ad['Peak queued']:.0f} packets instead of "
        f"{s['Peak queued']:.0f}, because packets wait inside the network instead of being dropped, and mean delay changes from "
        f"{s['Mean delay (steps)']:.2f} to {ad['Mean delay (steps)']:.2f} steps. Time for queues to fall to 2 packets or fewer after the burst averaged "
        f"{s['Recovery (steps)']:.0f} steps for static and {ad['Recovery (steps)']:.0f} for adaptive, among the runs that recovered, so adaptive routing "
        "is not simply faster to recover. One limit of my model: each router runs Dijkstra using the congestion state of every router, so this is "
        "closer to a link-state protocol with perfect, instant information than to routers that only see their neighbours.")


if __name__ == "__main__":
    r = Report("Midterm Question 2: Mesa Adaptive Routing", date="November 2026")
    write_section(r)
    r.h2("Program output"); r.pre(log.getvalue())
    r.code_file(os.path.abspath(__file__), "Appendix: Python code")
    r.save(os.path.join(HERE, 'Q2_Report.html'))
    print("report written")
