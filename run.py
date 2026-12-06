import numpy as np
from experiment import ROOT, read_json, run_series, trajectory
from instance import Instance

DATA = Instance(read_json(ROOT / "items.json"))


def offspring(pop, fitness, method, rng, c):
    size, n = pop.shape
    idx = rng.integers(size, size=(2, size, c["tournament"]))
    winners = np.take_along_axis(idx, fitness[idx].argmax(2)[..., None], 2)
    a, b = pop[winners[..., 0]]
    cross = (rng.random((size, 1)) < c["crossover"]) & (rng.random((size, n)) < .5)
    children = np.where(cross, b, a)
    if method == "repair_group":
        for row in children:
            if rng.random() < c["group_mutation"]:
                g = DATA.optional[rng.integers(len(DATA.optional))]
                choice = rng.integers(len(g)+1)
                row[g] = False
                if choice < len(g):
                    row[g[choice]] = True
    else:
        children ^= rng.random(children.shape) < c["bit_probability"]
    return children


def simulate(method, rng, c):
    size, n = c["population"], len(DATA.items)
    raw = rng.random((size, n)) < c["initial_bit_probability"]
    raw[0] = False
    raw[0, DATA.required] = True
    best, best_score = None, -1
    trace, raw_valid, valid = [], 0, 0
    for gen in range(c["generations"]+1):
        if method == "random":
            raw = DATA.random_feasible(rng, size)
        # Проверки ограничений для диагностики не запрашивают ценность рюкзака.
        pre = DATA.violations(raw)
        pop = DATA.repair(raw) if method.startswith("repair") else raw.copy()
        raw_valid += int((pre == 0).sum())
        value, violations = DATA.assess(pop)
        valid += int((violations == 0).sum())
        fitness = value - DATA.penalty*violations
        i = fitness.argmax()
        if violations[i] == 0 and value[i] > best_score:
            best, best_score = pop[i].copy(), int(value[i])
        trace.append(dict(generation=gen, evaluations=size*(gen+1), score=best_score))
        if gen < c["generations"] and method != "random":
            j = fitness.argmin()
            pop[j], fitness[j] = best, best_score
            raw = offspring(pop, fitness, method, rng, c)
    count = trace[-1]["evaluations"]
    return (dict(score=best_score, evaluations=count, raw_feasible=raw_valid/count,
                 feasible=valid/count, weight=int(best @ DATA.weight)),
            trace, dict(items=np.flatnonzero(best).tolist()))


def figures(out, rows, history, specimens, cfg):
    trajectory(out, history, cfg, "Ценность лучшего допустимого рюкзака")


if __name__ == "__main__":
    run_series(simulate, figures)
