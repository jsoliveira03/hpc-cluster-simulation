# HPC Cluster Simulation

Discrete-event simulation of a 16-node HPC cluster, built twice: once in **GPSS World** and once as an independent **Python event-scheduling simulator**, used to verify the GPSS model.

Developed for the *Statistical Modeling and Design of Experiments* course of the Master in Innovation and Research in Informatics (MIRI) at the Facultat d'Informàtica de Barcelona (UPC), Fall 2025.

![BPMN model of the HPC job life cycle](docs/hpc_bpmn.png)

## The system

- 16 identical compute nodes and a single shared network link.
- Jobs arrive as a Poisson process with rate λ and are one of three types:
  - **A** (50%): needs 2 nodes
  - **B** (30%): needs 4 nodes
  - **C** (20%): needs 8 nodes
- Each job waits for its nodes (FIFO), runs a compute phase, then does network I/O. Compute and I/O times are exponential.
- Every 8 hours the cluster goes into a 15-minute maintenance window. Maintenance is non-preemptive: it only starts when all nodes are free.
- Each run lasts 10,000 minutes, with a 1,000-minute warm-up whose statistics are discarded.

## What the Python simulator does

`simulation.py` implements the model with an event list (a priority queue of arrival, compute-end, I/O-end and maintenance events) and time-weighted statistics. For each arrival rate λ ∈ {0.4, 0.8, 1.2, 2.0} it runs 20 independent replications and reports means and 95% confidence intervals (Student's t, 19 degrees of freedom) for:

- throughput (jobs/min)
- node and network utilization
- average network queue length
- response time per job type (A, B, C)

## Results

Mean over 20 replications (`results/python_results.xlsx`):

| λ (jobs/min) | Throughput (jobs/min) | Node utilization | Network utilization | Response time, type A (min) |
|---|---|---|---|---|
| 0.4 | 0.216 | 92% | 46% | 2,577 |
| 0.8 | 0.217 | 92% | 46% | 3,984 |
| 1.2 | 0.214 | 92% | 45% | 4,495 |
| 2.0 | 0.218 | 92% | 46% | 4,892 |

Throughput stays at about 0.22 jobs/min whatever the arrival rate, and node utilization stays at 92%. Every tested load is above the cluster's capacity, so the compute nodes are the bottleneck and response times keep growing with λ. The Python results agree with the GPSS model (`results/gpss_results.xlsx`), which verifies its implementation. The full analysis, including the design of experiments and validation, is in [`docs/report.pdf`](docs/report.pdf).

## Running it

```bash
pip install -r requirements.txt
python simulation.py
```

The results are written to `results/python_results.xlsx`, with one sheet per arrival rate and a summary sheet with the confidence intervals.

## Repository contents

| Path | Contents |
|---|---|
| `simulation.py` | Python event-scheduling simulator and experiment runner |
| `gpss/hpc_model.gps` | GPSS World model |
| `results/` | Results from both implementations |
| `docs/` | Report and BPMN diagram |

## Authors

Group 8: José Luis Pascual Sánchez, José Pedro Soares de Oliveira and Leidy Vanesa Vidales González.
