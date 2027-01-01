# Pyfrontier: A data envelopment analysis module

<div align="center"><img src="./images/logo.png" height="200"/></div>

[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://codecov.io/gh/NibuTake/PyDEA)
[![License](https://img.shields.io/github/license/NibuTake/PyDEA?color=blue)](LICENSE)
[![codecov](https://codecov.io/gh/NibuTake/PyDEA/branch/main/graph/badge.svg?token=EL44JBAYOT)](https://codecov.io/gh/NibuTake/PyDEA)

[Install](#installation)| [Docs](https://nibutake.github.io/PyDEA/index.html) | [Contribution](./CONTRIBUTING.md)

Pyfrontier is a data envelopment analysis for Python user. Our main motivation is to encourage more people to use DEA effectively and contribute to the development of DEA field.

## Installation

This module is provided by [PyPI](https://pypi.org/project/Pyfrontier/).

```
pip install Pyfrontier
```

Linear programs are solved with the CBC bundled with PuLP 3, or with HiGHS
where there is none that runs: PuLP 4, which pip installs on Python 3.12
and later, and Apple Silicon without Rosetta.
Weights and slacks can differ between the two when the optimum is not
unique, and scores in their last digits. HiGHS is more precise: with CBC,
`is_efficient` can be wrong when values in a column span several orders of
magnitude, and `MultipleDEA` scores when values are around 1e7.

## Tutorial

Each row is a unit. Both units produce one unit of output, but the first
uses twice as much input. Its input efficiency under constant returns
to scale is 0.5. See the [worked example](tutorials/src/01_usecase/01_input_crs.py)
for a case with multiple inputs.

```python
import numpy as np
from Pyfrontier.frontier_model import EnvelopDEA

inputs = np.array([[2.0], [1.0]])
outputs = np.array([[1.0], [1.0]])
dea = EnvelopDEA(frontier="CRS", orient="in")
dea.fit(inputs, outputs)
print(dea.result[0].score)  # 0.5
```

### Can a coding agent save tokens without losing test quality?

[Run the coding agent example from source](tutorials/src/02_advanced/01_coding_agents.py)
to compare prompt and completion savings, see why averaging policies can
hide a quality failure, and select an observed policy for a follow-up trial.
The example uses synthetic data.

[Compare repair rules on paired drafts](tutorials/src/02_advanced/02_repair_rules.py)
to see how much of a hindsight saving survives when a decision can only
use information available before repair. The example checks each defect
separately and evaluates the selected rule on a fresh batch.

## Directional distance (available from source)

Use `DirectionalDEA` to measure how far a unit can move in a chosen direction.
For example, reduce prompt tokens while keeping the generation budget and
the observed number of passed checks fixed at the target.

```python
import numpy as np
from Pyfrontier.frontier_model import DirectionalDEA

inputs = np.array([[120, 10], [80, 10], [70, 15]])
outputs = np.array([[4], [4], [4]])
model = DirectionalDEA(frontier="VRS")
model.fit(inputs, outputs, gx=[1, 0], gy=[0])
first = model.result[0]
print(first.score)              # 40.0
print(first.virtual_dmu.input)  # [80. 10.]
print(first.weights)            # [0.0, 1.0, 0.0]
assert first.reference_weights() == {1: 1.0}
```

The score is the maximum nonnegative `beta` with a feasible target
`(x - beta * gx, y + beta * gy)`. Larger scores mean more room to improve
in the selected direction. A zero component leaves the corresponding target
unchanged. The weighted reference can still use less input or produce more
output than that target. A zero score alone does not rule out slack.

Both directions accept a shared vector or a matrix matching the corresponding
data. Each row must have a positive component in at least one of the two
directions. Set `gx=inputs` and `gy=[0]` in this single-output example
to measure the proportional input reduction instead. The default is VRS.
CRS, NIRS and NDRS are also supported.

## Additive targets (available from source)

How much could unit A save on each input and gain in output? The additive
model reports these changes in the original units. Use `virtual_dmu` to
apply the reported slacks while retaining the observed ID and label.

```python
import numpy as np
from Pyfrontier.frontier_model import AdditiveDEA

model = AdditiveDEA("VRS")
model.fit(
    np.array([[5.0, 4.0], [3.0, 3.0]]),
    np.array([[1.0], [2.0]]),
    index=np.array([71, 93]),
    labels=np.array(["A", "B"]),
)
assert model.result[0].reference_weights() == {1: 1.0}
target = model.result[0].virtual_dmu
assert (target.id, target.label) == (71, "A")
np.testing.assert_allclose(target.input, [3.0, 3.0])
np.testing.assert_allclose(target.output, [2.0])
```

The reference for A is B at position 1 (observation ID 93). Both
`AdditiveResult` and `EnvelopResult` expose `reference_weights(threshold=0.0)`.
Keys index the local `weights` list from zero. Super-efficiency removes the
evaluated row before indexing. The filter keeps intensities strictly above
a finite, nonnegative threshold and preserves their original scale.

## Slacks-based measure (available from source)

Use `SBMDEA` to evaluate input excesses and output shortfalls together.
For instance, one unit may match its peer on one input and one output
yet still have room for improvement on the other two dimensions.

```python
from Pyfrontier.frontier_model import SBMDEA

model = SBMDEA(frontier="VRS")
model.fit(inputs=[[4, 8], [2, 8]], outputs=[[1, 2], [1, 6]])
first = model.result[0]
print(first.score)               # 0.375
print(first.virtual_dmu.input)   # [2. 8.]
print(first.virtual_dmu.output)  # [1. 6.]
assert first.reference_weights() == {1: 1.0}
```

This is the non-oriented [Tone (2001) model](https://doi.org/10.1016/S0377-2217(99)00407-5)
for strictly positive data. It minimizes (1 − mean relative input excess)
divided by (1 + mean relative output shortfall). In this example the means
are 0.25 and 1, so the score is 0.75 / 2. A score of 1 indicates efficiency.
Inspect `x_slack` and `y_slack` for the changes in original units and
`weights` for the peer combination. The default is VRS. CRS, NIRS and
NDRS are also available.

## Free Disposal Hull (available from source)

Use `FDH` when a benchmark must be a single observed unit. This example
compares three units producing the same output.

```python
from Pyfrontier.frontier_model import FDH

x = [[3, 3], [1, 4], [4, 1]]
y = [[1], [1], [1]]
fdh = FDH(orient="in")
fdh.fit(x, y)
print(fdh.result[0].score)    # 1.0
print(fdh.result[0].weights)  # [1.0, 0.0, 0.0]
```

The other two units each use more of one input. Neither can replace
the first unit. Convex VRS DEA can instead average them to use
`[2.5, 2.5]`, giving an input score of 5/6.

Inputs and outputs must be finite and strictly positive. The input
score is the smallest feasible radial multiplier. With `orient="out"`
the score is the largest feasible output multiplier. The nonzero weight
locates the observed peer. The projection includes any remaining slacks.

## Stepwise FDH benchmarks (available from source)

Use `fdh_paths` to choose intermediate targets that occur in the data.
Each step moves to the next better layer without increasing any input
or reducing any output. For instance, consider two resource counts per
task and a constant output.

```python
from Pyfrontier.frontier_model import fdh_paths

rows = fdh_paths([[7, 8], [3, 5], [5, 7], [4, 6]], [[1]] * 4)
print(rows[0].layer)  # 4
print(rows[0].path)   # (0, 2, 3, 1)
assert rows[0].peer_at(2) == 3
assert rows[0].peer_at(1) == 1
```

Use `peer_at(layer)` to look up an original row position by absolute
layer. The starting layer gives the row itself. In the example, row 3
is the intermediate target at layer 2, and row 1 is the final target.
Only integer layers from 1 through the starting layer are valid.

Layer one contains all undominated observations, including duplicates.
Remove it and repeat to form the remaining layers. A radial score of one
can still leave slack, so layers use strict Pareto dominance. Each step
selects the dominating row in the immediately better layer with the
smallest sum of range-normalized absolute changes across inputs and
outputs. Constant columns contribute zero. Ties favor the earliest row.

Paths use original row positions and include the starting row. Reaching a nearby
observation's performance through a particular intervention still requires
independent validation. Use finite, strictly positive matrices and
comparable tasks. See [stepwise benchmarking in DEA](https://www.mdpi.com/2071-1050/8/7/600)
for background on intermediate targets.

A low-cost row can reach layer one even when its output is too low to
be a useful target. Set a lower bound for each output before comparing
peers. For example, require at least four passing checks out of five.

```python
from Pyfrontier.frontier_model import fdh_paths

rows = fdh_paths([[1], [6], [4]], [[2], [4], [5]], min_outputs=[4])
assert [(row.id, row.path) for row in rows] == [(1, (1, 2)), (2, (2,))]
```

You can also limit resource use with one ceiling per input. Here the
budget admits a row that spends exactly four units.

```python
from Pyfrontier.frontier_model import fdh_paths

rows = fdh_paths([[1], [6], [4]], [[2], [4], [5]], min_outputs=[4], max_inputs=[4])
assert [row.id for row in rows] == [2]
```

Only rows meeting every bound enter the layers and the distance ranges.
IDs still refer to the original data. Omit either vector for no limit on
that side. Supply finite nonnegative bounds. A zero output floor leaves
that column unrestricted. A zero input ceiling gives an empty list
because input and output data must be strictly positive.

## Super-efficiency rankings (available from source)

```python
from Pyfrontier.frontier_model import super_efficiency

pairs = super_efficiency([[2], [1], [4]], [[1], [1], [1]])
print([(r.score, rank) for r, rank in pairs])
# [(0.5, 2), (2.0, 1), (0.25, 3)]
```

Each row competes against the other rows only. The second unit can
double its input before reaching the frontier of its peers. Input
scores rank from high to low. With `orient="out"` the raw output factor
ranks from low to high. Equal scores share a rank (1, 1, 3). Results
stay in input order. Weights omit the evaluated row. Use the rank and
score for comparison, since the ordinary score-one test does not
identify super-efficient units.

Use at least two rows of strictly positive, finite data. The default
is CRS. Under `frontier="VRS"`, excluding an extreme row may leave no
feasible comparison. A non-optimal solve raises `RuntimeError` with
the zero-based row and solver status. For unranked results, use
`EnvelopDEA("CRS", "in", super_efficiency=True)`.

## Window analysis (available from source)

How much of a score change comes from a different comparison group?
Here one unit produces the same output in three periods. Each window
contains two consecutive periods.

```python
from Pyfrontier.frontier_model import window_analysis

rows = window_analysis(
    [[[2]], [[4]], [[1]]],
    [[[1]], [[1]], [[1]]],
    width=2,
    period_ids=["Jan", "Feb", "Mar"],
    unit_ids=["A"],
)
print([(r.start, r.result.score) for r in rows if r.period == "Feb"])
# [(0, 0.5), (1, 0.25)]
assert rows[2].peer_position(1) == (2, 0)  # March, unit A in the original panel
assert rows[2].reference_weights() == {(2, 0): 1.0}
```

February has the same input in both windows. Its benchmark improves
from two units of input in January to one in March. The lower score
reflects a different peer set. The second comparison uses future data.

Use strictly positive arrays shaped (period, unit, feature). A width
of one fits each period separately. A width equal to the number of
periods pools the entire panel. Rows retain the original period and unit
IDs. Window positions are zero-based and the stop position is exclusive.

By default the window advances one period at a time. Set `step=width`
for non-overlapping blocks. For example, with eight periods, `width=3`
and `step=3` fit windows starting at 0 and 3. The last two periods
do not form a full window. A step larger than the width leaves gaps.

## Two-stage network DEA

```python
from Pyfrontier.frontier_model import network_analysis

x, z, y = [[6], [2], [3]], [[2], [4], [1]], [[2], [1], [3]]
plan = network_analysis(x, z, y, frontier="CRS")[0]
print(plan.reference_weights(1))  # approximately {2: 0.666667}
print(plan.score, plan.targets[0])  # approximately 1/18 and [2/3]
```

Use `plan.reference_weights(stage, threshold=0.0)` to find peers at a
zero-based stage. Keys are original row positions. Only weights strictly
above the threshold are returned, without rescaling.

Stage 0 can use 1/6 of the second row to supply 2/3 intermediate units.
Stage 1 uses 2/3 of the third row to turn that flow into 2 final units.
This uses 1/3 of an input unit compared with the observed 6. Holding the
flow at 2 with `link="fixed"` raises the input factor to 1/6. Fixed flow
can leave excess output. Each stage has its own returns-to-scale constraint
(VRS by default). This radial model assumes no other inputs or outputs
between stages. The plan describes a feasible benchmark under those
assumptions, not a prediction of the effect of a process change.

## Nonradial network savings

```python
from Pyfrontier.frontier_model import nonradial_network_analysis

costs = [[10, 10], [2, 9], [9, 2]]
output = [[1], [1], [1]]
flow = [[1], [0], [2]]
plan = nonradial_network_analysis(costs, [output, output], [flow], target=0)
print(plan.stage_savings)  # (8.0, 8.0)
print(plan.total_saving)   # 9.0
print(plan.reference_weights(0))  # first stage of the joint plan
print(plan.savings_against(costs[0]).sum())  # 9.0, allocated across stages
print(plan.savings_against(costs[0], relative=True))  # fractions by stage
```

Use `savings_against` with any finite nonnegative baseline vector to
compare the same joint plan against different budgets. Negative values
indicate overruns. Relative comparisons require strictly positive costs.
The allocation may vary across joint optima. For each zero-based stage,
`reference_weights(stage, threshold=0.0)` maps the original row positions
to shares in that joint plan. It keeps values strictly above the cutoff
without rescaling. The separate stage bounds may use different peers.

For a serial network with K stages, pass one cost column per stage in a
common unit, K output matrices and K - 1 intermediate matrices. Use finite
nonnegative data. Include the target and only the desired reference rows.
Each stage has its own convex combination of peers (VRS). Each cost is
capped at its observed level, each output is maintained or increased and
adjacent projections of every intermediate must match.

The cheapest peer at stage 0 supplies zero flow. The cheapest at stage 1
requires two units. Each could save eight on its own, but together they
can save at most nine. The joint optimum maximizes the sum of absolute
cost reductions. Its `weights`, `targets` and `projected_costs` describe
one feasible plan. Each stage bound comes from a separate optimization.
For positive costs this joint objective corresponds to input-oriented
[Network SBM](https://ideas.repec.org/p/ngi/dpaper/07-08.html) with one
input per stage and target cost shares as weights under the same constraints.
Absolute savings also accommodate zero costs.

## Dynamic DEA with carry-over

```python
from Pyfrontier.frontier_model import dynamic_analysis

x = [[[4], [1], [3]], [[4], [3], [1]]]
y = [[[1], [1], [1]], [[1], [1], [1]]]
stock = [[[4], [1], [3]]]
plan = dynamic_analysis(x, y, stock)[0]
print(plan.score, plan.targets[0])  # 0.5 and [2.]
```

Evaluated separately, each period can reduce the first unit's input
from 4 to 1. Those two plans disagree on the stock at the boundary
(1 versus 3). Under VRS, equal mixes of the last two peers can agree
on 2, so each period uses 2. Fixing the stock at 4 with
`boundary="fixed"` rules out any contraction. This model estimates a
single proportional change across all periods with continuity of the
projected stocks. A rolling window instead changes the peer pool.

## Dynamic network DEA

```python
from Pyfrontier.frontier_model import dynamic_network_analysis

x = [[[4], [1], [3]], [[4], [3], [1]]]
y = [[[1], [1], [1]], [[1], [1], [1]]]
z = [[[4], [1], [3]], [[4], [1], [3]]]
plan = dynamic_network_analysis(x, y, intermediates=z, final_carry=z[:1])[0]
print(plan.score, plan.targets)  # 0.5 and three vectors of [2.]
```

Both stages must agree on the intermediate quantity in each period.
Here the second-stage stock uses the same coefficients as the flow, so
continuity there also constrains the first stage. Use `carry` for stocks
at stage 0, `final_carry` for stocks at stage 1, or supply both. In a
two-stage model, weights are ordered by period then stage. Targets list
all intermediate flows first, then the boundaries for each supplied
stock panel in stage order.

## Smooth bootstrap for radial input efficiency

```python
import numpy as np
from Pyfrontier.frontier_model import bootstrap_analysis

rng = np.random.default_rng(73)
y = rng.uniform(1, 4, (100, 1))
x = 2 * y * (1 + rng.exponential(0.25, y.shape))
rows = bootstrap_analysis(x, y, frontier="CRS", n_resamples=2000, seed=42)
print(rows[0].score, rows[0].corrected, rows[0].lower, rows[0].upper)
```

This homogeneous smooth bootstrap follows the approach of
[Simar and Wilson (1998)](https://doi.org/10.1287/mnsc.44.1.49).
Use independent units with a common distribution of radial inefficiency
independent of frontier location. Overlapping windows and repeated runs
on one task violate independence. Check sensitivity to bandwidth and
replication count. Bounds are approximate and pointwise.

The implementation smooths reciprocal input scores with a reflected
Gaussian kernel. Its default bandwidth is 1.06 times the root mean square
distance from one times the sample size to the power -1/5. Supply
`bandwidth` to override it. We rescale to preserve the reflected second
moment, project observations to the estimated frontier and multiply
their inputs by the smoothed distances. Each original unit is evaluated
against every pseudo frontier. A replicate may exceed one.

For a numerical check, let the observed score be 1 and the five replicate
scores be the reciprocals of 1, 0.9, 0.8, 0.7 and 0.6. Subtracting the
mean reciprocal error gives a corrected distance of 1.2. Inverting gives
a corrected score of 5/6 and a bias of 1/6. The 10th and 90th percentiles
of reciprocal error are -0.36 and -0.04 under linear interpolation. The
80% basic interval on the score scale is [25/34, 25/26]. This small fixture
checks arithmetic only. General models solve one LP per unit per draw
plus the original fit. The single-input, single-output CRS case uses a
closed form.

## Malmquist productivity change

```python
from Pyfrontier.frontier_model import malmquist_index

x = [[[10], [10]], [[10], [10]]]
y = [[[10], [5]], [[12], [9]]]
rows = malmquist_index(x, y, period_ids=["before", "after"], unit_ids=["A", "B"])
b = rows[1]
print(b.productivity_change, b.efficiency_change, b.technical_change)
# approximately 1.8, 1.5, 1.2
```

At the same input, B's output rose from 5 to 9 (80% growth). Its
efficiency rose from 5/10 to 9/12, a factor of 1.5. The frontier moved by
a factor of 1.2. These factors multiply. A unit can catch up even when
the frontier retreats.

The frontier can move in opposite directions at different output mixes.
`technical_change_factors` holds each observation fixed and compares the
old and new technologies. It returns `(d00 / d10, d01 / d11)` in observation
order. Their geometric mean is `technical_change`.

```python
from Pyfrontier.frontier_model import malmquist_index

x = [[[1], [1]], [[1], [1]]]
y = [[[2, 1], [4, 2]], [[1, 6], [2, 8]]]
row = malmquist_index(x, y)[0]
print(row.technical_change_factors)  # approximately (0.5, 4.0)
```

At the first unit's old output mix, the maximum feasible scale falls
from 2 to 1. At its new mix, it rises from 1/3 to 4/3. The overall
technical change factor is about 1.41, despite the local decline.

This output-oriented index assumes constant returns to scale. Each
period has its own frontier. The four output distances include both
cross-period comparisons, which may exceed one. The index is the
geometric mean of the two productivity ratios. Supply a balanced panel
with comparable measurement units, workloads and quality criteria.
See [Statistics Canada, Appendix A](https://publications.gc.ca/Collection/Statcan/11F0027M/11F0027MIE2003010.pdf#page=30)
for the distance-function decomposition.

## Conditional DEA and FDH

```python
from Pyfrontier.frontier_model import conditional_analysis

x, y = [[1], [4], [2]], [[1], [1], [1]]
z = [[0], [5], [5]]
local = conditional_analysis(x, y, z, bandwidth=0)
print(local[1].peers, local[1].result.score)  # (1, 2) and 0.5
assert local[1].reference_weights() == {2: 1.0}
pooled = conditional_analysis(x, y, z, bandwidth=5)
print(pooled[1].result.score)  # 0.25
```

Each unit is compared with rows within its environmental bandwidth in
**every** coordinate, including the endpoints. A zero bandwidth requires
an exact match. A vector sets separate radii in the original units. Use
`frontier="FDH"` for an observed benchmark or the default VRS to allow
convex combinations within the neighborhood. Weight k corresponds to
`peers[k]`. Use `reference_weights()` for a dictionary mapping original
row positions to positive weights. Here row 2 is the only reference for
row 1. Set `threshold=0.01` to keep only weights strictly above 0.01.
The method preserves solver values, which need not sum to one.

Check several bandwidths and report the neighborhood sizes.
An isolated observation is efficient by construction. Conditioning alone
does not establish the effect of changing the environment.

This local reference set uses rectangular support, following the conditional
frontier approach of [Daraio and Simar](https://www.econstor.eu/bitstream/10419/89561/1/499988523.pdf#page=16).

## Order-m partial frontiers

How much does a benchmark depend on one exceptional observation?
`order_m` averages the best radial factor in **m uniform draws with replacement**
from the eligible observations. It integrates over the empirical distribution
exactly, so you can compare several values of m without a random seed.

```python
from Pyfrontier.frontier_model import order_m

rows = order_m([[1], [3]], [[1], [1]], m=2)
print(rows[1].peers)  # (0, 1)
print(rows[1].score)  # 0.5
```

Three of the four equally likely pairs contain the first row, so the expected
input factor for the second row is `(3 * 1/3 + 1) / 4`. As m increases, it
approaches the FDH score of 1/3. With finite m, input scores may exceed one.

Use positive 2D data. Input orientation draws from rows producing at least
the evaluated outputs in every column. For `orient="out"`, rows must use
no more of any input, and the expected expansion factor may fall below one.
Pass both `environment` and `bandwidth` to further restrict the draw pool as
in `conditional_analysis`. Inspect `peers` for small pools and report m.

See Cazals, Florens and Simar (2002), *Nonparametric frontier estimation:
a robust approach*.

## Undesirable outputs

Use `undesirable_analysis` when reducing a jointly produced bad output
can also reduce useful production. This directional distance model uses
[Kuosmanen's weak disposability formulation](https://doi.org/10.1111/j.1467-8276.2005.00788.x).
Each peer can scale its two types of outputs down together while retaining
the inputs. Peers can scale by different amounts.

```python
from Pyfrontier.frontier_model import undesirable_analysis

rows = undesirable_analysis(
    inputs=[[1], [1]],
    good_outputs=[[1], [2]],
    bad_outputs=[[2], [2]],
    gx=[0], gy=[0], gb=[1],
)
print(rows[0].score, rows[0].bad_target)  # 1.0 (1.0,)
assert sum(rows[0].reference_weights().values()) == 1.0
```

At half activity, the second peer produces one good unit and one bad unit.
The first peer can therefore halve its bad output while maintaining production.

Supply finite nonnegative 2D data and direction vectors or per-row directions.
The score is the maximum step along `(-gx, +gy, -gb)`. Input use can be below
its target and useful production above its target. Bad outputs must match
their targets exactly. A zero bad output with a positive reduction direction
therefore forces a zero step. The scale restriction (default VRS) applies
to the sum of `active` and `inactive` weights. The call
`row.reference_weights(threshold=0.01)` returns each peer's combined
input weight above 0.01, keyed by its zero-based input row position.
Filtering keeps the original scale. Only active weights produce
outputs. The model permits an observed peer with clean production and does
not enforce null jointness.

## Communication

- [Issues](https://github.com/NibuTake/PyDEA/issues) for bug reports and feature requests.
- [Discussion](https://github.com/NibuTake/PyDEA/discussions) for any questions.

## Contributing

Interested in contributing? See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup, testing, and documentation guidelines.

## References

We use [ref.bib](./tutorials/ref.bib) for tutorial.
These are read by [bibtexparser](https://bibtexparser.readthedocs.io/en/master/) and automatically quoted and displayed at the specified location.
