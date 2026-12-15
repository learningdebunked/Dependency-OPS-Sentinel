# RootBench: an open benchmark for root-cause analysis

RootBench checks whether a root-cause tool names the right culprit when a failure spreads
through a microservice system. It ships with DOS, but any tool can be scored through a
small adapter, and every number below can be reproduced with one command.

- **Simulated scenarios** where failures spread the way real ones do: a broken service
  slows and fails every service that calls it, retries multiply load, saturated services
  queue and drop requests. Each scenario covers one of four causes: a bad deploy, a
  configuration change, a scale-down, or a slow network link.
- **Change events** (deploys, configuration changes, scaling) are passed to the tool
  alongside metrics, as a deploy pipeline would report them. Network problems have none.
- **RCAEval replay**: the same adapters can be scored on
  [RCAEval](https://github.com/phamquiluan/RCAEval)'s 735 recorded failure cases from real
  microservice systems.
- **Baselines**: a z-score detector and a random ranker, so a tool's score means something.

## Run it

```bash
pip install -e .
python scripts/train_analyzer.py               # DOS needs a trained model (~1 minute)
python -m dos_sentinel.bench run               # DOS + baselines on the built-in suite
python -m dos_sentinel.bench run --repeat 5    # each scenario with 5 different seeds
python -m dos_sentinel.bench list              # the scenarios
```

Options: `--adapter NAME` (repeatable; `dos`, `dos-calibrated`, `z-score`, `random`,
`http`), `--scenarios PATH` for your own scenario files, `--json` and `--markdown` to save
reports, `--adapter http --url URL` to score any server that speaks DOS's `POST /analyze`.

## Results

DOS model trained with `scripts/train_analyzer.py` defaults; built-in suite with 5 seeds per
scenario (50 cases). CI reruns this on every pull request and posts the table to the run's
summary, so numbers can shift slightly between training runs.

| Tool | Cases | AC@1 | AC@3 | Avg@5 | Detected | Ticks to detect | False alarms | Blamed a victim |
|---|---|---|---|---|---|---|---|---|
| dos | 50 | 70% | 70% | 73% | 0% | – | 0% | 0% |
| dos-calibrated | 50 | 60% | 78% | 74% | 100% | 0.1 | 30% | 34% |
| z-score | 50 | 60% | 80% | 74% | 100% | 0.1 | 0% | 40% |
| random | 50 | 10% | 30% | 30% | 0% | – | 0% | 0% |

One seed per scenario:

| Case | Fault | Root cause | dos | dos-calibrated | z-score |
|---|---|---|---|---|---|
| shop-payments-bad-deploy | code_change | payments | ✅ payments, not detected | ✅ payments | ✅ payments |
| shop-db-bad-deploy | code_change | db | ✅ db, not detected | ❌ payments | 🟡 orders |
| shop-auth-bad-deploy | code_change | auth | ✅ auth, not detected | ✅ auth, false alarm | ✅ auth |
| shop-inventory-pool-shrink | config_change | inventory | ✅ inventory, not detected | ✅ inventory | ✅ inventory |
| shop-orders-retry-storm | config_change | orders | ❌ db, not detected | ✅ orders | ✅ orders |
| shop-gateway-scale-down | scale_down | gateway | ✅ gateway, not detected | ✅ gateway | ✅ gateway |
| shop-network-orders-payments | network_latency | orders->payments | ❌ orders, not detected | ❌ orders | ❌ orders |
| boutique-currency-bad-deploy | code_change | currency | ✅ currency, not detected | ✅ currency, false alarm | 🟡 checkout |
| boutique-cart-scale-down | scale_down | cart | ✅ cart, not detected | ✅ cart | ✅ cart |
| boutique-network-checkout-payment | network_latency | checkout->payment | ❌ checkout, not detected | ❌ checkout | ❌ checkout |

✅ right at first alert · 🟡 in the top 3 · ❌ wrong

### What this says about DOS today

- **Out of the box, DOS never raises an alert here.** Its model was trained on a simulator
  with a narrow range of values (CPU around 15%, for example). RootBench's healthy services
  run at realistic loads (CPU around 30%), so DOS scores every service close to 1.0 from the
  start, its adaptive threshold settles above that, and nothing is ever flagged. Ranking its
  raw scores still puts the right service first in 7 of 10 scenarios, but an operator would
  never see it. The model needs to be trained on more varied data, or to normalise each
  service against its own history.
- **`dos-calibrated`** is DOS with each service's metrics rescaled using only its first 10
  snapshots. It then detects every fault within a tick and ranks about as well as the
  z-score baseline, with slightly fewer victims blamed (34–36% vs 40%) but more false alarms
  (between 4% and 30% of cases, depending on the training run, vs 0%).
- **Shared dependencies are hard.** When `db` breaks, the calibrated model usually blames
  `payments`, one of the two services that call it.
- **No tool can name a slow link yet.** All of them blame the caller (`orders`, `checkout`).
  DOS can only rank services (#55).
- DOS doesn't use change events yet (#54), which would settle most of the code,
  configuration and scaling cases.

## Metrics

For each case the runner records the tool's answer at the **first tick after the fault
where it flagged anything**, which is what an on-call engineer sees first. If it never
flagged anything, its last ranking is used.

| Metric | Meaning |
|---|---|
| AC@k | The right answer is in the top k |
| Avg@5 | Mean of AC@1 to AC@5 |
| Detected | Flagged anything after the fault started |
| Ticks to detect | Ticks from the fault to the first flag, over detected cases |
| False alarms | Share of cases with any flag before the fault |
| Blamed a victim | The top answer was a service that only suffered because it depends on the root cause |

## Scenario format

Scenarios are YAML. Topologies can be shared with `extends`.

```yaml
extends: topologies/shop.yaml            # services, edges and traffic
name: shop-payments-bad-deploy
description: A new version of payments fails a quarter of requests...
seed: 101
ticks: 60                                # from the topology unless set here
faults:
  - {type: code_change, target: payments, start: 30, version: v2,
     error_rate: 0.25, latency_factor: 8, cpu_add: 20}
expected: {root_cause: payments, fault_type: code_change}
```

A topology lists services, edges and where traffic enters:

```yaml
traffic: {entry: gateway, rps: 120}
services:
  payments: {replicas: 2, capacity_rps: 50, latency_ms: 9, cpu_base: 6, memory: 23,
             timeout_ms: null, retries: 0}
edges:
  - {caller: orders, dependency: payments, calls: 0.6}   # or "orders -> payments"
```

| Fault | Parameters | Change event |
|---|---|---|
| `code_change` | `version`, `error_rate` (added), `latency_factor`, `cpu_add`, `memory_add` | `deploy` |
| `config_change` | `capacity_factor`, `timeout_ms`, `retries`, `description` | `config` |
| `scale_down` | `replicas` | `scale` |
| `network_latency` (target `caller->dependency`) | `latency_ms`, `loss` | none |

Faults can end early with `end: TICK`, and a scenario can have several. `also_accept` under
`expected` lists other answers that count as right.

### How the simulator works

Each tick, traffic enters at one service and flows down the graph (`calls` per request,
times retries). A service's latency is its own processing time, stretched by queueing as
it nears capacity (`replicas × capacity_rps`), plus the time it waits on each dependency.
Past capacity it drops requests. A call fails if the dependency fails, the link drops it,
or it runs past the caller's timeout (latencies are treated as exponential); retries make a
failure less likely but multiply load on the dependency. CPU follows utilisation. Every
run is deterministic for a given seed.

## Benchmark your own tool

Subclass `Adapter` (or any object with `name`, `reset` and `observe`):

```python
from dos_sentinel.bench import Adapter, Diagnosis, load_suite, run, scenario_case
from dos_sentinel.bench.report import markdown

class MyTool(Adapter):
    name = "my-tool"

    def reset(self, services, edges):          # edges: (caller, dependency) pairs
        ...

    def observe(self, tick, metrics, events):  # metrics[service][metric]; events: changes
        return Diagnosis(flagged=[...], ranking=["most-likely", "next", ...])

results = run([MyTool()], [scenario_case(s) for s in load_suite()])
print(markdown(results))
```

Metrics per service are `rps`, `error_rate` (0–1), `latency_ms`, `cpu_usage` and
`memory_usage` (percent). A ranking entry is a service name or `"caller->dependency"`.
Results for other tools are welcome as pull requests to this page.

## RCAEval

RCAEval's datasets are large (RE1 is 390 MB, all three are several GB). Download them with
their tools, then:

```bash
python -m dos_sentinel.bench run --no-scenarios --rcaeval data/RE1 --edges ob_edges.json
```

The loader keeps the metrics DOS understands (throughput, errors, latency, CPU, memory),
averages them over 15-second steps, and rescales each series so its pre-fault median and
spread match DOS's training data (only pre-fault data is used). RCAEval doesn't include
call graphs, so pass `--edges` with a JSON list of `[caller, dependency]` pairs if you have
one. We haven't published RCAEval numbers yet; the loader is tested on files in RCAEval's
format.

## Limitations

- The simulator is a model, not a real system: no garbage collection, caches, cold starts,
  noisy neighbours or partial outages.
- Ten scenarios on two topologies is a start. Larger generated graphs and several
  simultaneous faults are next (#53).
- Scenario parameters were chosen by hand so each fault is visible; a tool tuned to these
  exact scenarios can overfit them. Use `--repeat` and your own scenarios.
