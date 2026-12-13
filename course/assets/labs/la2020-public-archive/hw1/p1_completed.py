import numpy as np

def p1_has_cycle(sets):
    rows = [np.asarray(row, dtype=int) for row in sets]
    while rows:
        first = rows.pop(0)
        if not np.any(first):
            return True
        source = np.flatnonzero(first == -1)[0]
        additions = []
        for row in rows:
            combined = first + row
            if not np.any(combined):
                return True
            if (np.sum(combined == 1) == 1
                    and np.sum(combined == -1) == 1
                    and np.flatnonzero(combined == -1)[0] == source):
                additions.append(combined)
        rows.extend(additions)
    return False
