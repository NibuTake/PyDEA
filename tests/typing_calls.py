from typing import TYPE_CHECKING, Dict, Tuple

from Pyfrontier.frontier_model import (
    SBMDEA,
    AdditiveDEA,
    DirectionalDEA,
    EnvelopDEA,
    conditional_analysis,
    fdh_paths,
    malmquist_index,
    network_analysis,
    nonradial_network_analysis,
    order_m,
    undesirable_analysis,
    window_analysis,
)

if TYPE_CHECKING:
    x = [[1.0], [2.0]]
    z = [[0.0], [0.0]]

    rows = conditional_analysis(x, x, z, 0.0, frontier="FDH", orient="out")
    weights: Dict[int, float] = rows[0].reference_weights(threshold=0.1)
    conditional_analysis(x, x, z, [0.0], frontier="CRS", orient="in")
    order_m(x, x, 2, orient="out", environment=z, bandwidth=0.0)
    order_m(x, x, 1, orient="in")
    fdh_paths(x, x, max_inputs=[2.0], min_outputs=[1.0])
    path = fdh_paths(x, x, min_outputs=[1.0])[0]
    peer: int = path.peer_at(1)

    change = malmquist_index([x, x], [x, x])[0]
    shifts: Tuple[float, float] = change.technical_change_factors
    change.technical_change_factors()  # ty: ignore[not-callable]

    window = window_analysis([x], [x], 1)[0]
    panel_weights: Dict[Tuple[int, int], float] = window.reference_weights(
        threshold=0.2
    )
    window.reference_weights(0.0)  # ty: ignore[too-many-positional-arguments]
    radial = EnvelopDEA("VRS", "in").result[0]
    radial_weights: Dict[int, float] = radial.reference_weights(threshold=0.2)
    radial.reference_weights(0.0)  # ty: ignore[too-many-positional-arguments]
    additive = AdditiveDEA("VRS").result[0]
    additive_weights: Dict[int, float] = additive.reference_weights()
    additive.reference_weights(0.0)  # ty: ignore[too-many-positional-arguments]
    directional = DirectionalDEA().result[0]
    intensity: Dict[int, float] = directional.reference_weights(threshold=0.2)
    directional.reference_weights(0.1)  # ty: ignore[too-many-positional-arguments]
    bad = undesirable_analysis(x, x, x, gx=[0], gy=[0], gb=[1])[0]
    totals: Dict[int, float] = bad.reference_weights()
    bad.reference_weights(0.1)  # ty: ignore[too-many-positional-arguments]
    sbm = SBMDEA().result[0]
    sbm_weights: Dict[int, float] = sbm.reference_weights(threshold=0.1)
    sbm.reference_weights(0.0)  # ty: ignore[too-many-positional-arguments]
    position: Tuple[int, int] = window.peer_position(0)
    window.peer_position(0.5)  # ty: ignore[invalid-argument-type]

    savings = nonradial_network_analysis([[2, 2], [1, 1]], [x, x], [z], target=0)
    savings.savings_against([2, 2], relative=True)
    savings.savings_against([2, 2], True)  # ty: ignore[too-many-positional-arguments]
    bound: float = savings.stage_savings[0]
    shares: Dict[int, float] = savings.reference_weights(0, threshold=0.01)
    savings.reference_weights(0.5)  # ty: ignore[invalid-argument-type]
    savings.reference_weights(0, 0.01)  # ty: ignore[too-many-positional-arguments]
    nonradial_network_analysis(x, [x, x], [z], 0)  # ty: ignore[too-many-positional-arguments, missing-argument]

    plan = network_analysis(x, x, x)[0]
    references: Dict[int, float] = plan.reference_weights(1, threshold=0.0)
    plan.reference_weights(0.5)  # ty: ignore[invalid-argument-type]
    plan.reference_weights(1, 0.0)  # ty: ignore[too-many-positional-arguments]

    # The unused-ignore-comment rule fails if these invalid calls become accepted.
    conditional_analysis(x, x, z, 0.0, frontier="unknown")  # ty: ignore[invalid-argument-type]
    conditional_analysis(x, x, z, 0.0, orient="up")  # ty: ignore[invalid-argument-type]
    fdh_paths(x, x, [1.0])  # ty: ignore[too-many-positional-arguments]
    rows[0].reference_weights(0.1)  # ty: ignore[too-many-positional-arguments]
    path.peer_at(1.0)  # ty: ignore[invalid-argument-type]
    order_m(x, x, 1.5)  # ty: ignore[invalid-argument-type]
    order_m(x, x, 1, orient="up")  # ty: ignore[invalid-argument-type]
