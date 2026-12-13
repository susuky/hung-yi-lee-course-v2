import sys
import numpy as np
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_wave(x, path = './wave.png'):
    plt.gcf().clear()
    plt.plot(x)
    plt.xlabel('n')
    plt.ylabel('xn')
    plt.savefig(path)

def plot_ak(a, path = './freq.png'):
    plt.gcf().clear()

    # Only plot the mag of a
    a = np.abs(a)
    plt.plot(a)
    plt.xlabel('k')
    plt.ylabel('ak')
    plt.savefig(path)

def CosineTrans(x, B):
    # TODO
    # implement cosine transform
    return B.T @ x

def InvCosineTrans(a, B):
    # TODO
    # implement inverse cosine transform
    return B @ a

def gen_basis(N):
    n = np.arange(N)[:, None]
    k = np.arange(N)[None, :]
    B = np.sqrt(2 / N) * np.cos(np.pi * (n + 0.5) * k / N)
    B[:, 0] = 1 / np.sqrt(N)
    return B

if __name__ == '__main__':
    # Do not modify these 2 lines
    signal_path = sys.argv[1]
    out_directory_path = sys.argv[2]

    # TODO
    # filter original waveform to f1-only and f3-only time-domain waveform
    x = np.loadtxt(signal_path)
    B = gen_basis(len(x))
    a = CosineTrans(x, B)
    selected = np.sort(np.argsort(np.abs(a))[-5:])
    keep1 = np.zeros_like(a)
    keep3 = np.zeros_like(a)
    keep1[selected[0]] = a[selected[0]]
    keep3[selected[2]] = a[selected[2]]
    f1 = InvCosineTrans(keep1, B)
    f3 = InvCosineTrans(keep3, B)
    
    # Do not modify these 3 lines
    plot_ak(a, path=os.path.join(out_directory_path, 'freq.png'))
    plot_wave(f1, path=os.path.join(out_directory_path, 'f1.png'))
    plot_wave(f3, path=os.path.join(out_directory_path, 'f3.png'))

