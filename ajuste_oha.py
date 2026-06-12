import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

df = pd.read_csv("dados_pendulo.csv")

t = df["tempo"].values
x = df["x"].values

def modelo(t, A, b, w, phi, x0):
    return A*np.exp(-b*t)*np.cos(w*t + phi) + x0

A0 = (x.max() - x.min())/2
b0 = 0.01
w0 = 2*np.pi/1.4
phi0 = 0
x00 = np.mean(x)

p0 = [A0, b0, w0, phi0, x00]

param, cov = curve_fit(
    modelo,
    t,
    x,
    p0=p0,
    maxfev=50000
)

A, b, w, phi, x0 = param

Q = w/(2*b)

print("\nRESULTADOS\n")
print(f"A     = {A:.4f}")
print(f"b     = {b:.6f}")
print(f"omega = {w:.6f}")
print(f"phi   = {phi:.6f}")
print(f"x0    = {x0:.4f}")
print(f"Q     = {Q:.4f}")

plt.figure(figsize=(12,6))

plt.scatter(
    t,
    x,
    s=4,
    label="Dados"
)

plt.plot(
    t,
    modelo(t,*param),
    linewidth=3,
    label="Ajuste"
)

plt.xlabel("Tempo (s)")
plt.ylabel("x (pixels)")
plt.title("Ajuste do Oscilador Harmônico Amortecido")
plt.grid()
plt.legend()

plt.show()