"""Генератор, дискретные ограничения, ремонт и точный эталон."""
import random
import numpy as np
from experiment import ROOT, save_json

CATEGORIES = ("Аптечка", "Навигатор", "Фонарь", "Горелка", "Тент", "Фильтр",
              "Котелок", "Коврик", "Термос", "Радиостанция", "Пауэрбанк", "Спальник")


def generate(seed=26226):
    rng = random.Random(seed)
    items = []
    for group, name in enumerate(CATEGORIES):
        for model, extra in zip(("лёгкий", "походный", "усиленный"), (0, 3, 7)):
            weight = rng.randint(2, 8) + extra
            items.append(dict(name=f"{name} · {model}", group=group, weight=weight,
                              value=2*weight+rng.randint(1, 16)))
    return dict(seed=seed, capacity=76, unit="100 г", required=[0, 3], items=items)


class Instance:
    def __init__(self, data):
        self.items = data["items"]
        self.capacity = data["capacity"]
        self.required = np.array(data["required"])
        self.weight = np.array([i["weight"] for i in self.items])
        self.value = np.array([i["value"] for i in self.items])
        labels = sorted({i["group"] for i in self.items})
        self.groups = [np.array([j for j, i in enumerate(self.items) if i["group"] == g])
                       for g in labels]
        self.optional = [g for g in self.groups if not np.isin(g, self.required).any()]
        self.penalty = int(self.value.sum()) + 1

    def violations(self, x):
        weight = x @ self.weight
        missing = len(self.required) - x[:, self.required].sum(axis=1)
        conflicts = sum(np.maximum(0, x[:, g].sum(axis=1)-1) for g in self.groups)
        violations = missing + conflicts + np.maximum(0, weight - self.capacity)
        return violations

    def assess(self, x):
        return x @ self.value, self.violations(x)

    def repair(self, x):
        x = x.copy()
        for g in self.groups:
            forced = np.intersect1d(g, self.required)
            if forced.size:
                x[:, g] = False
                x[:, forced] = True
            else:
                active = x[:, g]
                keep = np.where(active, self.value[g]/self.weight[g], -1).argmax(axis=1)
                x[:, g] = False
                x[np.arange(len(x)), g[keep]] = active.any(axis=1)
        mass = x @ self.weight
        for j in np.argsort(self.value/self.weight, kind="stable"):
            if j in self.required:
                continue
            drop = (mass > self.capacity) & x[:, j]
            x[drop, j] = False
            mass[drop] -= self.weight[j]
        return x

    def random_feasible(self, rng, size):
        x = np.zeros((size, len(self.items)), dtype=bool)
        x[:, self.required] = True
        mass = x @ self.weight
        # Каждый рюкзак обходит группы в своём случайном порядке.
        order = rng.random((size, len(self.optional))).argsort(axis=1)
        groups = np.array(self.optional)
        for column in order.T:
            item = groups[column, rng.integers(groups.shape[1], size=size)]
            take = (rng.random(size) < 0.9) & (mass+self.weight[item] <= self.capacity)
            x[np.arange(size)[take], item[take]] = True
            mass[take] += self.weight[item[take]]
        return x

    def optimum(self):
        # DP хранит лучшую ценность при каждой точной массе после целых групп.
        states = {int(self.weight[self.required].sum()): int(self.value[self.required].sum())}
        for g in self.optional:
            nxt = states.copy()
            for mass, value in states.items():
                for j in g:
                    m = mass + int(self.weight[j])
                    if m <= self.capacity:
                        nxt[m] = max(nxt.get(m, 0), value + int(self.value[j]))
            states = nxt
        return max(states.values())


if __name__ == "__main__":
    save_json(ROOT / "items.json", generate())
