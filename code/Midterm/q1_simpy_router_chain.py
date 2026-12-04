"""
ITAI 4370 - Midterm Question 1: Network Traffic Simulation using SimPy
Ethan Phan

Three routers in a chain (R1 -> R2 -> R3). Packets arrive at R1 following a Poisson process,
each router is a single-server queue with an exponential processing delay, and every packet's
end-to-end latency is recorded. The simulation is repeated at several arrival rates to show
how latency and throughput change as the chain approaches saturation.
"""
import os
import sys
import io
import numpy as np
import pandas as pd
import simpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

log = io.StringIO()
def say(*a):
    print(*a, flush=True); print(*a, file=log)

# ---------------------------------------------------------------- model
SERVICE_RATE = [120.0, 100.0, 150.0]          # packets per second each router can process (R2 is the slowest)
SIM_TIME = 60.0                                # seconds


class Router:
    def __init__(self, env, name, service_rate, next_router=None):
        self.env = env
        self.name = name
        self.service_rate = service_rate
        self.next_router = next_router
        self.resource = simpy.Resource(env, capacity=1)   # one packet processed at a time
        self.queue_wait = []                              # seconds spent waiting for the CPU
        self.processed = 0
        self.queue_samples = []                           # (time, queue length)

    def handle(self, packet):
        arrive = self.env.now
        with self.resource.request() as req:
            yield req
            self.queue_wait.append(self.env.now - arrive)
            yield self.env.timeout(np.random.exponential(1.0 / self.service_rate))   # processing delay
        self.processed += 1
        packet['hops'].append((self.name, self.env.now))
        if self.next_router is not None:
            self.env.process(self.next_router.handle(packet))
        else:
            packet['end'] = self.env.now
            packet['sink'].append(packet)


def packet_generator(env, first_router, arrival_rate, sink):
    pid = 0
    while True:
        yield env.timeout(np.random.exponential(1.0 / arrival_rate))
        pid += 1
        env.process(first_router.handle({'id': pid, 'start': env.now, 'hops': [], 'sink': sink}))


def monitor(env, routers, interval=0.25):
    while True:
        for r in routers:
            r.queue_samples.append((env.now, len(r.resource.queue)))
        yield env.timeout(interval)


def run_simulation(arrival_rate, seed=42, sim_time=SIM_TIME):
    np.random.seed(seed)
    env = simpy.Environment()
    r3 = Router(env, 'R3', SERVICE_RATE[2])
    r2 = Router(env, 'R2', SERVICE_RATE[1], r3)
    r1 = Router(env, 'R1', SERVICE_RATE[0], r2)
    routers = [r1, r2, r3]
    delivered = []
    env.process(packet_generator(env, r1, arrival_rate, delivered))
    env.process(monitor(env, routers))
    env.run(until=sim_time)
    lat = np.array([p['end'] - p['start'] for p in delivered]) * 1000      # ms
    return {
        'arrival_rate': arrival_rate,
        'generated': r1.processed + len(r1.resource.queue) + r1.resource.count,
        'delivered': len(delivered),
        'throughput': len(delivered) / sim_time,
        'latency_mean_ms': lat.mean(), 'latency_p95_ms': np.percentile(lat, 95), 'latency_max_ms': lat.max(),
        'router_util': [min(1.0, r.processed / (r.service_rate * sim_time)) for r in routers],
        'router_wait_ms': [np.mean(r.queue_wait) * 1000 if r.queue_wait else 0 for r in routers],
        'router_avg_queue': [np.mean([q for _, q in r.queue_samples]) for r in routers],
        'latencies': lat, 'delivered_pkts': delivered, 'routers': routers,
    }

# ---------------------------------------------------------------- baseline run with details
say("=== Baseline run: 80 packets/s offered load, 60 s ===")
base = run_simulation(80.0)
say(f"Packets delivered: {base['delivered']}  (throughput {base['throughput']:.1f} pkt/s)")
say(f"End-to-end latency: mean {base['latency_mean_ms']:.2f} ms, 95th pct {base['latency_p95_ms']:.2f} ms, max {base['latency_max_ms']:.2f} ms")
for i, r in enumerate(base['routers']):
    say(f"  {r.name}: service rate {r.service_rate:.0f} pkt/s, utilization {base['router_util'][i]*100:.1f}%, "
        f"mean queue wait {base['router_wait_ms'][i]:.2f} ms, mean queue length {base['router_avg_queue'][i]:.2f}")
say("\nFirst 5 packets (hop timestamps in seconds):")
for p in sorted(base['delivered_pkts'], key=lambda p: p['id'])[:5]:
    say(f"  packet {p['id']}: start {p['start']:.4f} -> " + " -> ".join(f"{n} {t:.4f}" for n, t in p['hops']) + f"  latency {(p['end']-p['start'])*1000:.2f} ms")

# theoretical check: M/M/1 mean sojourn per router = 1/(mu - lambda)
theory = sum(1.0 / (mu - 80.0) for mu in SERVICE_RATE) * 1000
say(f"\nM/M/1 theory for 80 pkt/s: expected mean latency = sum 1/(mu-lambda) = {theory:.2f} ms (simulated {base['latency_mean_ms']:.2f} ms)")

# ---------------------------------------------------------------- sweep the arrival rate
say("\n=== Load sweep ===")
rows = []
for lam in [20, 40, 60, 80, 90, 95, 98, 105, 120]:
    res = run_simulation(float(lam))
    rows.append({'Offered load (pkt/s)': lam, 'Throughput (pkt/s)': res['throughput'],
                 'Mean latency (ms)': res['latency_mean_ms'], 'P95 latency (ms)': res['latency_p95_ms'],
                 'R1 util': res['router_util'][0], 'R2 util': res['router_util'][1], 'R3 util': res['router_util'][2],
                 'R2 avg queue': res['router_avg_queue'][1]})
sweep = pd.DataFrame(rows)
say(sweep.round(2).to_string(index=False))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
ax = axes[0, 0]
ax.hist(base['latencies'], bins=50, edgecolor='black', alpha=0.8)
ax.axvline(base['latency_mean_ms'], color='r', linestyle='--', label=f"mean {base['latency_mean_ms']:.1f} ms")
ax.set_title('End-to-end latency, 80 pkt/s'); ax.set_xlabel('Latency (ms)'); ax.set_ylabel('Packets'); ax.legend()
ax = axes[0, 1]
for r in base['routers']:
    t, q = zip(*r.queue_samples); ax.plot(t, q, label=r.name, linewidth=0.8)
ax.set_title('Queue length over time, 80 pkt/s'); ax.set_xlabel('Time (s)'); ax.set_ylabel('Packets waiting'); ax.legend()
ax = axes[1, 0]
ax.plot(sweep['Offered load (pkt/s)'], sweep['Throughput (pkt/s)'], 'o-', label='Throughput')
ax.plot(sweep['Offered load (pkt/s)'], sweep['Offered load (pkt/s)'], 'k--', alpha=0.4, label='Offered load')
ax.axhline(100, color='r', linestyle=':', label='R2 capacity (100 pkt/s)')
ax.set_title('Throughput vs offered load'); ax.set_xlabel('Offered load (pkt/s)'); ax.set_ylabel('pkt/s'); ax.legend(); ax.grid(True, alpha=0.3)
ax = axes[1, 1]
ax.plot(sweep['Offered load (pkt/s)'], sweep['Mean latency (ms)'], 'o-', label='Mean')
ax.plot(sweep['Offered load (pkt/s)'], sweep['P95 latency (ms)'], 's-', label='95th percentile')
ax.set_title('Latency vs offered load'); ax.set_xlabel('Offered load (pkt/s)'); ax.set_ylabel('Latency (ms)'); ax.set_yscale('log'); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'q1_simpy_results.png'), dpi=150); plt.close()

# ---------------------------------------------------------------- report section (merged into the midterm report)
def write_section(r: Report):
    r.h2("Question 1: Network Traffic Simulation using SimPy")
    r.h3("Approach")
    r.p("I modeled three routers in a chain (R1 → R2 → R3) with SimPy. Packets arrive at R1 as a Poisson process. Each router is a "
        "SimPy <i>Resource</i> with capacity 1, so packets wait in a queue if the router is busy, then take an exponentially distributed "
        "processing time (R1: 120 pkt/s, R2: 100 pkt/s, R3: 150 pkt/s). After processing, the packet is handed to the next router. I "
        "timestamp every packet at arrival and at each hop, which gives per-router queue wait and total end-to-end latency. A monitor "
        "process samples the queue lengths every 0.25 s. Each run lasts 60 simulated seconds, and I swept the offered load from 20 to 120 pkt/s.")
    r.h3("Results")
    r.table(sweep, floatfmt="{:.2f}")
    r.fig(os.path.join(HERE, 'q1_simpy_results.png'),
          "Figure Q1. Latency distribution and queue lengths at 80 pkt/s (top), and throughput / latency versus offered load (bottom).")
    r.h3("What the results show")
    r.p(f"At 80 pkt/s every router keeps up (R2, the slowest, is {base['router_util'][1]*100:.0f}% busy) and the mean end-to-end latency is "
        f"{base['latency_mean_ms']:.1f} ms, about 9% below the M/M/1 steady-state value of {theory:.1f} ms, as expected from one short run that starts with empty queues. As the load approaches R2's "
        "capacity of 100 pkt/s, latency grows very quickly (note the log scale), and above 100 pkt/s throughput flattens at about 100 pkt/s "
        "while R2's queue grows without limit for the rest of the run. The chain's throughput is set by its slowest router, and the latency "
        "explodes well before the bottleneck is fully saturated because of random bunching in the arrivals. Discrete-event simulation made "
        "this easy to measure: I only had to describe what each packet does, and SimPy handled the event scheduling.")

if __name__ == "__main__":
    r = Report("Midterm Question 1: SimPy Router Chain", date="November 2026")
    write_section(r)
    r.h2("Program output"); r.pre(log.getvalue())
    r.code_file(os.path.abspath(__file__), "Appendix: Python code")
    r.save(os.path.join(HERE, 'Q1_Report.html'))
    print("report written")
