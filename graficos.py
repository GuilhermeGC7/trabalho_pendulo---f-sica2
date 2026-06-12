import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dados_pendulo.csv")

plt.figure(figsize=(10,5))
plt.plot(df["tempo"], df["x"])
plt.xlabel("Tempo (s)")
plt.ylabel("x (pixels)")
plt.grid()
plt.show()

plt.figure(figsize=(10,5))
plt.plot(df["tempo"], df["y"])
plt.xlabel("Tempo (s)")
plt.ylabel("y (pixels)")
plt.grid()
plt.show()