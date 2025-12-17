import math
import cmath
import matplotlib.pyplot as plt
import numpy as np

# Newton-Raphson for 5x = cos(x) + 3
def f1(x):
    return 5*x - math.cos(x) - 3
def df1(x):
    return 5 + math.sin(x)

x = 0.5
epsilon = 0.0001
newton = []
while True:
    x_new = x - f1(x)/df1(x)
    newton.append(x_new)
    if abs(x_new - x) < epsilon:
        break
    x = x_new

# Secant for e^(-x) = x
def f2(x):
    return math.exp(-x) - x

x0, x1 = 0, 1
secant = [x0, x1]
while True:
    x2 = x1 - f2(x1)*(x1 - x0)/(f2(x1) - f2(x0))
    secant.append(x2)
    if abs(x2 - x1) < epsilon:
        break
    x0, x1 = x1, x2

# False Position for x^3 - 3x + 1 = 0 (3 iterations)
def f3(x):
    return x**3 - 3*x + 1
a, b = 0, 1
false_pos = []
for _ in range(3):
    x_fp = (a*f3(b) - b*f3(a)) / (f3(b) - f3(a))
    false_pos.append(x_fp)
    if f3(a) * f3(x_fp) < 0:
        b = x_fp
    else:
        a = x_fp

# Müller for x^4 - 3x^3 + x^2 + x + 1
def f4(x):
    return x**4 - 3*x**3 + x**2 + x + 1

x0, x1, x2 = 0+0j, 1+0j, 2+0j
muller = [x0, x1, x2]
i = 3
while True:
    h1 = x1 - x0
    h2 = x2 - x1
    δ1 = (f4(x1) - f4(x0)) / h1
    δ2 = (f4(x2) - f4(x1)) / h2
    a_coef = (δ2 - δ1) / (h2 + h1)
    b_coef = a_coef*h2 + δ2
    c_coef = f4(x2)
    rad = cmath.sqrt(b_coef**2 - 4*a_coef*c_coef)
    den = b_coef + rad if abs(b_coef + rad) > abs(b_coef - rad) else b_coef - rad
    x3 = x2 - 2*c_coef/den
    muller.append(x3)
    if abs(x3 - x2) < epsilon:
        break
    x0, x1, x2 = x1, x2, x3
    i += 1

# Plot all methods together
plt.figure(figsize=(12, 6))
plt.plot(range(1, len(newton)+1), newton, marker='o', label='Newton-Raphson')
plt.plot(range(1, len(secant)), secant[1:], marker='s', label='Secant')
plt.plot(range(1, len(false_pos)+1), false_pos, marker='^', label='False Position')
plt.plot(range(1, len(muller)), [abs(x) for x in muller[1:]], marker='x', label="Müller |x|")

plt.title("Convergence of Root-Finding Methods")
plt.xlabel("Iteration")
plt.ylabel("Approximation of root (or |x| for complex)")
plt.grid(True)
plt.legend()
plt.show()

