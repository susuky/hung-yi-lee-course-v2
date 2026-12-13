"""Try one threshold classifier on the lesson's eight constructed examples."""
population = [
    (1000, "P"), (2000, "P"), (3000, "P"), (4000, "D"),
    (5000, "P"), (6000, "D"), (7000, "D"), (8000, "D"),
]
thresholds = [1, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 10000]

def error(h, data):
    wrong = sum(("D" if e >= h else "P") != y for e, y in data)
    return wrong / len(data)

def fit(indices):
    train = [population[i] for i in indices]
    h = min(thresholds, key=lambda t: error(t, train))
    return h, error(h, train), error(h, population)

if __name__ == "__main__":
    print("A:", fit([0, 2, 3, 4]))
    print("B:", fit([3, 5, 6, 7]))
    print("All eight:", fit(list(range(8))))
