# Colosseum exporter

`driver/colosseum_export_fast.py` exports Colosseum MDPs (DeepSea, FrozenLake, RiverSwim, SimpleGrid) to the tabular
format of the project: transition probabilities, mean rewards `R(s, a)`, start distribution, gamma = 0.95, horizon
100, no terminal states. The `prepare --panel colosseum2029` phase of the Test 1 runner calls it with sampler seed
2029; the Test 1 protocol records its SHA-256.

It needs a separate Python 3.9 environment with Colosseum installed from its repository at commit `981b344`
(`pip install -e <colosseum checkout>`). The Test 1 runner holds the paths of that environment and checkout on the
original machine; change them before a new run.

`driver/expectile_fix.py` is imported by the runners when they compute pilot features and labels: it applies to the
archived IQL the documented fix of its expectile step (when rounding leaves no valid split because action values are
tied), the same rule as `code/oeh/tabular.py`.

The pipeline that ran the two development Colosseum panels (13 and 14 October 2026) is in the authors' development archive (available on request); the labels of the confirmatory panel are in
[`artifacts/week8/colosseum_confirm_2026-10-14/`](../../artifacts/week8/colosseum_confirm_2026-10-14/).
