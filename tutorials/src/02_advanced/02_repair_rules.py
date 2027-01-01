"""
Which token savings can a repair rule actually attain?
=====================================================

Suppose we can either rewrite two files or send a local patch. Testing
both on the same draft shows which one was cheaper. A coding agent must
choose **before** it knows the outcome. How much does this limit savings?

These six synthetic drafts each have two recorded continuations. Costs
include the shared search and first draft once per continuation. Each
row records prompt and completion tokens in that order.
"""

from itertools import product

import numpy as np

from Pyfrontier.frontier_model import FDH

# %%
# Record only information available at decision time in the state.
# States 0, 1 and 2 mean static errors only, test failures only and both.
# Every draft needs a repair.

state = np.array([0, 0, 1, 1, 2, 2])
rewrite = np.array([[1000, 600]] * 6)
patch = np.array(
    [[500, 300], [600, 500], [500, 250], [300, 200], [400, 900], [400, 900]]
)

# %%
# Keep the identity of each check
# -------------------------------
# Assume all repaired implementations pass and their tests run correctly
# on the reference implementation. Two flags indicate whether each test
# suite catches two deliberately introduced defects. On draft four the
# patch catches a different defect. The total alone hides that loss.

before = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [1, 1], [1, 1]])
after = before.copy()
after[3] = [0, 1]
safe_patch = (after >= before).all(axis=1)
print("Drafts losing a check", np.flatnonzero(~safe_patch) + 1)

# %%
# Benchmark a finite set of rules
# -------------------------------
# Each decision unit is a whole rule. Enumerate the small set of binary
# choices and exclude those that lose any baseline check on any draft.
# Every surviving rule meets the same quality requirement, encoded as
# one unit of output. The all-rewrite baseline comes first.


def benchmark(groups):
    rules = []
    costs = []
    labels, positions = np.unique(groups, return_inverse=True)
    for choices in product([False, True], repeat=len(labels)):
        use_patch = np.array(choices)[positions]
        if np.any(use_patch & ~safe_patch):
            continue
        rules.append(choices)
        costs.append(np.where(use_patch[:, None], patch, rewrite).sum(axis=0))

    model = FDH("in")
    model.fit(costs, np.ones((len(costs), 1)))
    baseline = model.results[0]
    peer = int(np.argmax(baseline.weights))
    cheapest = int(np.argmin(np.sum(costs, axis=1)))
    print("FDH rule", rules[peer], costs[peer])
    print("Minimum total rule", rules[cheapest], costs[cheapest])
    return baseline.score, rules[peer], costs[peer], costs[cheapest]


# %%
# In hindsight we can choose separately for each draft. The best radial
# factor is the larger of 4600/6000 and 2850/3600. This gives a bound
# on simultaneous savings for this sample.

oracle, _, _, _ = benchmark(np.arange(len(state)))
print(f"Hindsight saving {1 - oracle:.1%}")

# %%
# Now impose the same decision for all drafts with the same state.
# The selected rule patches only static errors. It uses 5100 prompt and
# 3200 completion tokens. The minimum-total rule also patches mixed
# failures and uses 3800 completion tokens, above the baseline of 3600.

score, rule, cost, cheapest_cost = benchmark(state)
print(f"State-based saving {1 - score:.1%}")
print(f"Gap on these drafts {(score - oracle) * 100:.1f} percentage points")

# %%
# Test the frozen rule
# --------------------
# Evaluate on fresh paired drafts. No outcomes from this batch entered
# the rule. Suppose a new static-only case loses a check when patched.
# The rule fails the deployment criterion despite the training savings.

new_state = np.array([0, 2])
new_before = np.array([[1, 1], [1, 1]])
new_after = np.array([[0, 1], [1, 1]])
use_patch = np.array(rule)[new_state]
selected = np.where(use_patch[:, None], new_after, new_before)
retained = bool(np.all(selected >= new_before))
print("Holdout keeps every check", retained)

# %%
# This example isolates one information restriction. Finer states can
# improve the in-sample bound but leave fewer examples per decision.
# Use independent tasks to assess both quality and cost before deployment.
# Enumeration grows exponentially with the number of decision groups.
