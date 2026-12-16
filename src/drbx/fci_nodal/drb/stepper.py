"""Nonautonomous SSPRK3 with an observation after each projected update."""


def stage_value(index, initial, current, tendency, h):
    """Combine the stage vectors before applying the new wall data."""
    euler = current + h * tendency
    if index == 0:
        return euler
    if index == 1:
        return .75 * initial + .25 * euler
    return initial / 3 + 2 * euler / 3


def ssprk3_step(rhs, U, t, h, *, prepare, update, m0):
    """Advance with an already validated state and a prepared initial stage.

    The update callback combines, projects and checks each stage before the
    next RHS. Return the final stage data for reuse in the next step.
    """
    f0, b0 = rhs(U, m0)
    m1 = prepare(t + h)
    y1 = update(0, U, U, f0, h, m1)
    f1, b1 = rhs(y1, m1)
    m2 = prepare(t + h/2)
    y2 = update(1, U, y1, f1, h, m2)
    f2, b2 = rhs(y2, m2)
    result = update(2, U, y2, f2, h, m1)
    return result, (b0, b1, b2), m1
