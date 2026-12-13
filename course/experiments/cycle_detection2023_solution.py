from scipy.sparse import csr_matrix

def has_cycle_from_edges(n, edges):
    adjacency = [[] for _ in range(n)]
    for u, v in edges:
        adjacency[u].append(v)

    # 0: 還沒走到；1: 目前路線上；2: 後面的邊已走完。
    color = [0] * n
    for start in range(n):
        if color[start] != 0:
            continue
        color[start] = 1
        stack = [(start, 0)]
        while stack:
            u, j = stack[-1]
            if j == len(adjacency[u]):
                color[u] = 2
                stack.pop()
                continue
            v = adjacency[u][j]
            stack[-1] = (u, j + 1)
            if color[v] == 1:
                return True
            if color[v] == 0:
                color[v] = 1
                stack.append((v, 0))
    return False

def p1_has_cycle(sets):
    B = csr_matrix(sets, dtype=int)
    B.eliminate_zeros()
    edges = []
    for row in range(B.shape[0]):
        first, last = B.indptr[row:row + 2]
        columns = B.indices[first:last]
        values = B.data[first:last]
        if len(columns) == 0:
            return True  # 一條自環的關聯列為零。
        source = columns[values == -1]
        target = columns[values == 1]
        if len(columns) != 2 or len(source) != 1 or len(target) != 1:
            raise ValueError("每條非自環邊需有一個 -1 與一個 +1。")
        edges.append((int(source[0]), int(target[0])))
    return has_cycle_from_edges(B.shape[1], edges)

def p2_has_cycle(sets):
    A = csr_matrix(sets)
    if A.shape[0] != A.shape[1]:
        raise ValueError("鄰接矩陣需為方陣。")
    source, target = A.nonzero()
    edges = list(zip(source.tolist(), target.tolist()))
    return has_cycle_from_edges(A.shape[0], edges)
