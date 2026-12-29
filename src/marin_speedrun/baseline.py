from math import exp, isfinite, log
from statistics import mean


def project(points, floor, target_flops):
    """Fit a power law above a supplied loss floor using log-space regression."""
    if len(points) < 3 or not isfinite(floor) or floor < 0:
        raise ValueError("Provide at least three measurements and a valid floor")
    if target_flops <= 0 or not isfinite(target_flops):
        raise ValueError("Invalid compute budget")
    for flops, bpb in points:
        if not isfinite(flops) or not isfinite(bpb) or flops <= 0 or bpb <= floor:
            raise ValueError("Compute must be positive and BPB above the floor")
    x = [log(flops) for flops, _ in points]
    y = [log(bpb - floor) for _, bpb in points]
    center_x, center_y = mean(x), mean(y)
    if len(set(x)) < 3:
        raise ValueError("Use three distinct compute budgets")
    slope = sum((a - center_x) * (b - center_y) for a, b in zip(x, y)) / sum(
        (a - center_x) ** 2 for a in x
    )
    intercept = center_y - slope * center_x
    return {
        "slope": slope,
        "floor": floor,
        "target_flops": target_flops,
        "projected_bpb": floor + exp(intercept + slope * log(target_flops)),
    }


def demo():
    points = [(1e18, 1.8), (1e19, 1.5), (1e20, 1.35), (1e21, 1.275)]
    return project(points, floor=1.2, target_flops=1e22)
