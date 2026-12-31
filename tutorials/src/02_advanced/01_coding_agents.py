"""
How many tokens could a coding agent save?
==========================================

Suppose four policies tackle the same ten coding tasks at a fixed
repository revision. Each row totals **all** requests, from the first
search to the last repair. All four pass the implementation checks.
Their generated tests differ in how many of the same six seeded defects
they catch. We count a detection only if the tests also pass on a correct
implementation.

These are synthetic data. In a real comparison, include failed attempts,
match task difficulty, model and retry budgets, and verify required checks
before treating any policy as a candidate for deployment.
"""

# %%
# Start with the cheapest policy
# ------------------------------
# The two input columns are prompt and completion tokens. Keep them
# separate so we can ask which resource to save. The outputs are tasks
# solved and defects detected.

import numpy as np

from Pyfrontier.frontier_model import FDH, DirectionalDEA

names = ["Baseline", "Short context", "Focused edit", "Extra checks"]
tokens = np.array([[10000, 4000], [5000, 3000], [8500, 3800], [11000, 2600]])
quality = np.array([[10, 5], [10, 2], [10, 5], [10, 6]])
for name, cost, result in zip(names, tokens.sum(axis=1), quality):
    print(f"{name:15} {cost:5} tokens, {result[0]} tasks, {result[1]} defects")

# %%
# Short context uses just 8,000 tokens. It detects three fewer
# defects than the baseline. Does that change the target?
#
# Hold quality constant
# ---------------------
# With variable returns to scale the directional model can mix policies.
# One unit of distance means saving 1,000 prompt tokens without increasing
# completion tokens. A zero output direction requires at least the current
# outputs. It puts no ceiling on further improvements.

model = DirectionalDEA("VRS")
model.fit(tokens, quality[:, :1], gx=[1000, 0], gy=[0])
tasks_only = model.result[0].score

model.fit(tokens, quality, gx=[1000, 0], gy=[0, 0])
with_tests = model.result[0].score
print(f"Tasks alone       {tasks_only * 1000:.0f} prompt tokens")
print(f"Tasks and defects {with_tests * 1000:.0f} prompt tokens")
np.testing.assert_allclose([tasks_only, with_tests], [5, 1.5])

# %%
# Counting detected defects cuts the prompt saving from 5,000 to 1,500.
# Focused edit realizes the latter saving and also uses 200 fewer completion
# tokens. Check defect identities too. Two suites with equal counts could
# miss different regressions.
#
# Ask a different question
# ------------------------
# Now save completion tokens with the prompt budget held at 10,000.
# The model mixes one sixth Short context with five sixths Extra checks.
# That averages 10,000 prompt tokens, about 2,667 completion tokens and
# 5.33 defects. A policy that fails our individual quality requirement
# has entered the average. For per-task guarantees, filter out ineligible
# policies before fitting and check the identities of missed defects.

model.fit(tokens, quality, gx=[0, 1000], gy=[0, 0])
completion = model.result[0].score
print(f"Completion saving {completion * 1000:.0f} tokens")
np.testing.assert_allclose(completion, 4 / 3)

# %%
# Find a policy to try
# --------------------
# Free Disposal Hull (FDH) uses a single observed peer. Its radial score
# asks how much both inputs can shrink together. Look up the actual
# counts for that peer to plan an experiment.

observed = FDH("in")
observed.fit(tokens, quality)
peer = int(np.argmax(observed.result[0].weights))
print(names[peer], tokens[0] - tokens[peer])
assert names[peer] == "Focused edit"

# %%
# Test Focused edit against Baseline on fresh matched tasks. Keep hidden
# checks and the defect suite fixed, and record which checks each policy
# loses. The observed difference of 1,700 tokens provides a benchmark.
# The trial must establish whether the change caused a saving.
#
# Count cached prompt tokens consistently. For a second view, subtract
# cache hits from prompts and rerun the comparison. If the objective is
# cost, use the actual rates for cached input, new input and output.
# Report runtime separately. A token count alone cannot measure latency.
