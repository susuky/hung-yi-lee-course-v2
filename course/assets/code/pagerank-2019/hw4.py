import sys
import numpy as np
import pandas as pd

def load(fname):
	f = open(fname, 'r').readlines()
	n = len(f)
	ret = {}
	for l in f:
		l = l.split('\n')[0].split(',')
		i = int(l[0])
		ret[i] = {}
		for j in range(n):
			if str(j) in l[1:]:
				ret[i][j] = 1
			else:
				ret[i][j] = 0
	ret = pd.DataFrame(ret).values
	return ret

def get_tran(g):
    t = g.astype(float)
    degree = t.sum(axis=0)
    connected = degree > 0
    t[:, connected] /= degree[connected]
    t[:, ~connected] = 1 / len(t)
    return t

def cal_rank(t, d=0.85, max_iterations=1000, alpha=0.001):
    score = np.full(len(t), 1 / len(t))
    for _ in range(max_iterations):
        updated = d * (t @ score) + (1 - d) / len(t)
        change = dist(updated, score)
        score = updated
        if change < alpha:
            break
    return score

def save(t, r):
    np.savetxt("1.txt", t, fmt="%.12g")
    ordering = np.argsort(-r, kind="stable")
    np.savetxt("2.txt", ordering, fmt="%d")

def dist(a, b):
	return np.sum(np.abs(a-b))

def main():
	graph = load(sys.argv[1])
	transition_matrix = get_tran(graph)
	rank = cal_rank(transition_matrix)
	save(transition_matrix, rank)

if __name__ == '__main__':
	main()

