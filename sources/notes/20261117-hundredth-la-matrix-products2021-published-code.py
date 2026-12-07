import sympy as s

x = s.symbols("x", real=True)
nodes = [s.Rational(i, 10) for i in range(-10, 11)]
V = s.Matrix([[1, t, t**2] for t in nodes])
G = V.T * V
a = s.Matrix([1, 2, 3])
h = s.sin(10*s.pi*x)

print(G)
print((a.T * G * a)[0])
print([s.simplify(h.subs(x, t)) for t in nodes])
print(s.integrate(h**2, (x, -1, 1)))
