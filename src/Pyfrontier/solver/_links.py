from typing import Sequence

import pulp

from Pyfrontier.domain.network_link import Link


def _balance_links(
    problem: pulp.LpProblem,
    peers: Sequence[Sequence[pulp.LpVariable]],
    links: Sequence[Link],
    row: int,
) -> None:
    for link in links:
        for column in link.values.T:
            scale = column.max()
            if scale == 0:
                continue
            unit = column / scale
            source = pulp.lpDot(peers[link.source], unit)
            target = pulp.lpDot(peers[link.target], unit)
            problem += source == target
            if link.fixed:
                problem += source == float(unit[row])
