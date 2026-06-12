import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

df = pd.read_csv("dados_pendulo.csv")

t = df["tempo"].values
x = df["x"].values

peaks, _ = find_peaks(
    x,
    distance=20,
    prominence=10
)

t_peaks = t[peaks]
x_peaks = x[peaks]

periodos = np.diff(t_peaks)

print("Número de máximos:", len(t_peaks))

if len(periodos) > 0:
    Tmedio = np.mean(periodos)
    f = 1 / Tmedio
    omega = 2*np.pi*f

    print(f"Período médio = {Tmedio:.4f} s")
    print(f"Frequência = {f:.4f} Hz")
    print(f"Omega = {omega:.4f} rad/s")

plt.figure(figsize=(12,6))

plt.plot(t, x, label="Dados")

plt.plot(
    t_peaks,
    x_peaks,
    "ro",
    label="Máximos"
)

plt.xlabel("Tempo (s)")
plt.ylabel("x (pixels)")
plt.grid()
plt.legend()

plt.show()