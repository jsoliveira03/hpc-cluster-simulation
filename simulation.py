import heapq
import random
import math
import statistics as stats
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import pandas as pd


# ==========================================================
# Data structures
# ==========================================================

@dataclass
class Job:
    jid: int
    jtype: int              # 1 = A, 2 = B, 3 = C
    nodes_needed: int
    comp_mean: float
    io_mean: float
    arrival_time: float     # Used for response time (MARK equivalent)


@dataclass(order=True)
class Event:
    time: float
    priority: int
    kind: str = field(compare=False)
    job: Optional[Job] = field(compare=False, default=None)


# ==========================================================
# HPC Cluster Simulator (Event Scheduling)
# Model assumptions (matches your GPSS logic):
# - 16 compute nodes represented as a capacity pool (nodes_free)
# - Jobs require P2 nodes and HOLD THEM during compute AND during network I/O
# - Network is single-server (network_busy + FIFO queue)
# - Maintenance happens every 8 hours (480 min), lasts 15 min,
#   and blocks all nodes (non-preemptive: it starts only when all nodes are free).
# - Warm-up until t=1000; statistics are reset at t=1000
# - Simulation ends at t=10000; measurements are from [1000, 10000]
# ==========================================================

class HPCSim:
    def __init__(
        self,
        n_nodes: int = 16,
        mean_interarrival: float = 1.25,
        k_hours: int = 8,
        maint_dur: float = 15.0,
        warmup: float = 1000.0,
        end_time: float = 10000.0,
        seed: int = 1234
    ):
        # Parameters
        self.n_nodes = n_nodes
        self.mean_interarrival = mean_interarrival
        self.maint_interval = float(k_hours) * 60.0
        self.maint_dur = maint_dur
        self.warmup = warmup
        self.end_time = end_time

        # RNG
        self.rng = random.Random(seed)

        # Resources
        self.nodes_free = n_nodes
        self.network_busy = False

        # Queues (FIFO)
        self.node_q: List[Job] = []
        self.net_q: List[Job] = []

        # Maintenance state
        self.maint_waiting = False
        self.maint_in_progress = False

        # Event list
        self.events: List[Event] = []
        self.time = 0.0
        self.next_jid = 1

        # Statistics (reset at warmup)
        self.reset_done = False
        self.last_time = 0.0
        self.area_nodes_busy = 0.0
        self.area_net_busy = 0.0
        self.area_netq = 0.0
        self.completed = 0
        self.rt: Dict[int, List[float]] = {1: [], 2: [], 3: []}

    # ---------------- Random helpers ----------------

    def exp(self, mean: float) -> float:
        """Exponential sample with a given mean (minutes)."""
        if mean <= 0:
            return 0.0
        return self.rng.expovariate(1.0 / mean)

    def job_type(self) -> int:
        """Discrete distribution: A=0.5, B=0.3, C=0.2."""
        u = self.rng.random()
        if u < 0.5:
            return 1
        elif u < 0.8:
            return 2
        else:
            return 3

    def job_params(self, t: int):
        """Return (nodes_needed, compute_mean, io_mean)."""
        if t == 1:
            return 2, 5.0, 1.0
        if t == 2:
            return 4, 12.0, 2.0
        return 8, 30.0, 5.0

    # ---------------- Event scheduling ----------------

    def schedule(self, time: float, prio: int, kind: str, job: Optional[Job] = None):
        heapq.heappush(self.events, Event(time, prio, kind, job))

    # ---------------- Statistics integration ----------------

    def update_areas(self, new_time: float):
        """Integrate time-weighted stats after warm-up RESET."""
        if not self.reset_done:
            self.last_time = new_time
            return

        dt = new_time - self.last_time
        if dt <= 0:
            self.last_time = new_time
            return

        nodes_busy = self.n_nodes - self.nodes_free
        self.area_nodes_busy += nodes_busy * dt
        self.area_net_busy += (1.0 if self.network_busy else 0.0) * dt
        self.area_netq += len(self.net_q) * dt
        self.last_time = new_time

    def do_reset(self):
        """Equivalent to GPSS RESET at warmup boundary."""
        self.reset_done = True
        self.last_time = self.time
        self.area_nodes_busy = 0.0
        self.area_net_busy = 0.0
        self.area_netq = 0.0
        self.completed = 0
        self.rt = {1: [], 2: [], 3: []}

    # ---------------- Core resource logic ----------------

    def start_maintenance_if_possible(self):
        """
        Start maintenance if it is waiting AND all nodes are free.
        This is non-preemptive 'drain-then-maintain'.
        """
        if self.maint_waiting and (self.nodes_free == self.n_nodes) and (not self.maint_in_progress):
            self.maint_waiting = False
            self.maint_in_progress = True

            # Block all nodes
            self.nodes_free = 0

            # Schedule maintenance end
            self.schedule(self.time + self.maint_dur, 0, "MAINT_END")

    def try_start_jobs(self):
        """Start compute for queued jobs if nodes are available."""
        # Maintenance can start only when the system is fully idle (all nodes free)
        self.start_maintenance_if_possible()
        if self.maint_in_progress:
            return

        while self.node_q:
            j = self.node_q[0]
            if self.nodes_free >= j.nodes_needed:
                self.node_q.pop(0)
                self.nodes_free -= j.nodes_needed
                self.schedule(self.time + self.exp(j.comp_mean), 5, "END_COMPUTE", j)
            else:
                break

    def try_start_network(self):
        """Start network I/O for queued jobs if the network is free."""
        if (not self.network_busy) and self.net_q:
            j = self.net_q.pop(0)
            self.network_busy = True
            self.schedule(self.time + self.exp(j.io_mean), 5, "END_IO", j)

    # ---------------- Event handlers ----------------

    def handle_arrival(self):
        """Job arrival event (Poisson via exponential interarrival)."""
        t = self.job_type()
        n, c, i = self.job_params(t)

        job = Job(self.next_jid, t, n, c, i, self.time)
        self.next_jid += 1

        # Enqueue to node queue
        self.node_q.append(job)
        self.try_start_jobs()

        # Schedule next arrival
        next_time = self.time + self.exp(self.mean_interarrival)
        if next_time <= self.end_time:
            self.schedule(next_time, 10, "ARRIVAL")

    def handle_end_compute(self, job: Job):
        """Compute finished; RELEASE nodes and then job requests the network."""
        # RELEASE nodes immediately after compute (to match the corrected GPSS)
        self.nodes_free += job.nodes_needed
        if self.nodes_free > self.n_nodes:
            self.nodes_free = self.n_nodes  # safety clamp

        # Now that nodes were freed, try to start waiting jobs
        self.try_start_jobs()

        # Proceed to network I/O
        if self.network_busy:
            self.net_q.append(job)
        else:
            self.network_busy = True
            self.schedule(self.time + self.exp(job.io_mean), 5, "END_IO", job)

    def handle_end_io(self, job: Job):
        """I/O finished; release network (nodes were already released at END_COMPUTE)."""
        # Release network and start next in NetQ
        self.network_busy = False
        self.try_start_network()

        # Collect metrics only after RESET
        if self.reset_done:
            self.completed += 1
            self.rt[job.jtype].append(self.time - job.arrival_time)

        # Maintenance may start now if system becomes fully idle (all nodes free)
        self.start_maintenance_if_possible()
        self.try_start_jobs()


    def handle_maint_arrival(self):
        """
        Maintenance arrives every maint_interval (480 min).
        It will start once all nodes are free.
        """
        self.maint_waiting = True

        # Schedule the next maintenance arrival
        next_time = self.time + self.maint_interval
        if next_time <= self.end_time:
            self.schedule(next_time, 0, "MAINT_ARRIVAL")

        # Try to start immediately if idle
        self.start_maintenance_if_possible()

    def handle_maint_end(self):
        """Maintenance ends; free all nodes and continue normal operation."""
        self.maint_in_progress = False
        self.nodes_free = self.n_nodes
        self.try_start_jobs()

    # ---------------- Run one replication ----------------

    def run(self):
        """
        Run one replication.

        Key alignment with the assignment:
        - Simulation time: [0, 10000]
        - Warm-up: [0, 1000] discarded (RESET at t=1000)
        - Maintenance: first at t=480 then every 480 minutes
        """
        # First arrival at time 0 (common in GPSS GENERATE with omitted start time)
        self.schedule(0.0, 10, "ARRIVAL")

        # First maintenance at 480 min (every 8 hours)
        self.schedule(self.maint_interval, 0, "MAINT_ARRIVAL")

        # Warm-up reset
        self.schedule(self.warmup, -1, "RESET")

        while self.events:
            ev = heapq.heappop(self.events)

            # Stop at end_time
            if ev.time > self.end_time:
                self.update_areas(self.end_time)
                self.time = self.end_time
                break

            # Advance time + integrate areas
            self.update_areas(ev.time)
            self.time = ev.time

            # Dispatch
            if ev.kind == "RESET":
                self.do_reset()
            elif ev.kind == "ARRIVAL":
                self.handle_arrival()
            elif ev.kind == "END_COMPUTE":
                self.handle_end_compute(ev.job)
            elif ev.kind == "END_IO":
                self.handle_end_io(ev.job)
            elif ev.kind == "MAINT_ARRIVAL":
                self.handle_maint_arrival()
            elif ev.kind == "MAINT_END":
                self.handle_maint_end()

        # Measurement window length
        T = max(1e-9, self.end_time - self.warmup)  # should be 9000

        def mean_or_none(xs: List[float]):
            return (sum(xs) / len(xs)) if xs else None

        return {
            "throughput": self.completed / T,  # jobs/min over [warmup, end_time]
            "util_nodes": self.area_nodes_busy / (self.n_nodes * T),
            "util_network": self.area_net_busy / T,
            "netQ": self.area_netq / T,
            "RT_A": mean_or_none(self.rt[1]),
            "RT_B": mean_or_none(self.rt[2]),
            "RT_C": mean_or_none(self.rt[3]),
            "n_done_A": len(self.rt[1]),
            "n_done_B": len(self.rt[2]),
            "n_done_C": len(self.rt[3]),
        }


# ==========================================================
# Experiment runner: 20 replications per lambda + Excel output
# ==========================================================

# Interpret scenarios as arrival RATES (jobs/min) per assignment
SCENARIO_LAMBDAS = [0.4, 0.8, 1.2, 2.0]
REPS = 20
BASE_SEED = 1234
OUT_XLSX = "results/python_results.xlsx"

# 95% CI for n=20 -> df=19
TCRIT_DF19 = 2.093


def ci95(values):
    """Compute mean, sd, n, and 95% CI half-width. Ignores None/NaN."""
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan"), 0, float("nan")
    if n == 1:
        return clean[0], 0.0, 1, float("nan")

    mean = stats.mean(clean)
    sd = stats.stdev(clean)
    half = TCRIT_DF19 * sd / math.sqrt(n)
    return mean, sd, n, half


def main():
    all_sheets = {}
    summary_rows = []

    for lam in SCENARIO_LAMBDAS:
        mean_interarrival = 1.0 / lam  # Poisson rate -> mean interarrival

        rows = []
        for r in range(1, REPS + 1):
            seed = BASE_SEED + r * 1000 + int(lam * 10000)

            sim = HPCSim(
                n_nodes=16,
                mean_interarrival=mean_interarrival,
                k_hours=8,
                maint_dur=15.0,
                warmup=1000.0,
                end_time=10000.0,
                seed=seed,
            )
            res = sim.run()

            rows.append({
                "lambda_jobs_per_min": lam,
                "mean_interarrival_min": mean_interarrival,
                "rep": r,

                "throughput_jobs_per_min": res["throughput"],
                "util_nodes": res["util_nodes"],
                "util_network": res["util_network"],
                "mean_netQ_len": res["netQ"],

                "RT_A_min": res["RT_A"],
                "RT_B_min": res["RT_B"],
                "RT_C_min": res["RT_C"],

                "n_done_A": res["n_done_A"],
                "n_done_B": res["n_done_B"],
                "n_done_C": res["n_done_C"],
            })

        df = pd.DataFrame(rows)
        all_sheets[f"λ={lam}"] = df

        # Summary stats
        metrics = [
            "throughput_jobs_per_min",
            "util_nodes",
            "util_network",
            "mean_netQ_len",
            "RT_A_min",
            "RT_B_min",
            "RT_C_min",
        ]

        for m in metrics:
            mean, sd, n, half = ci95(df[m].tolist())
            summary_rows.append({
                "lambda_jobs_per_min": lam,
                "metric": m,
                "n_used": n,
                "mean": mean,
                "stdev": sd,
                "ci95_halfwidth": half,
                "ci95_low": mean - half if n >= 2 and not math.isnan(half) else float("nan"),
                "ci95_high": mean + half if n >= 2 and not math.isnan(half) else float("nan"),
            })

    all_sheets["Summary"] = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        for name, df in all_sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)

    print(f"Saved: {OUT_XLSX}")


if __name__ == "__main__":
    main()
