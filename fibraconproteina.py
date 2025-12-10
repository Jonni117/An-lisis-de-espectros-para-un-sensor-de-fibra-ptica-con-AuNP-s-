import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


file_path = r"proyecto acabado.csv"


df_raw = pd.read_csv(file_path, sep=',', engine='python', header=0)
num_info = []
for i, col in enumerate(df_raw.columns):
    conv = pd.to_numeric(df_raw[col].astype(str).str.replace(',', '.').str.strip(), errors='coerce')
    num_info.append((i, col, int(conv.notna().sum()), conv))


num_info_sorted = sorted(num_info, key=lambda x: x[2], reverse=True)
idx_x, col_x, _, conv_x = num_info_sorted[0]
idx_y, col_y, _, conv_y = num_info_sorted[1]


x = conv_x.values.astype(float)
y = conv_y.values.astype(float)
mask = (~np.isnan(x)) & (~np.isnan(y))
x, y = x[mask], y[mask]


order = np.argsort(x)
x, y = x[order], y[order]


n = len(y)
win = int(min(max(5, n // 50), 101))
if win % 2 == 0: win += 1

y_med = pd.Series(y).rolling(window=win, center=True, min_periods=1).median().to_numpy()
residual = y - y_med
sigma = np.nanstd(residual)
k = 4.0  
spikes = residual > (k * sigma)


y_clean = y.copy()
good_mask = ~spikes
y_clean[spikes] = np.interp(x[spikes], x[good_mask], y[good_mask])


y_norm = (y_clean - np.min(y_clean)) / (np.max(y_clean) - np.min(y_clean))


peak_idx = np.argmax(y_norm)
peak_wl = x[peak_idx]
peak_val = y_norm[peak_idx]


mask_band = (x >= 520) & (x <= 580)
if mask_band.any():
    xb = x[mask_band]
    yb = y_norm[mask_band]
    peak_idx2 = np.argmax(yb)
    peak_wl2 = xb[peak_idx2]
    peak_val2 = yb[peak_idx2]
else:
    peak_wl2, peak_val2 = None, None

plt.figure(figsize=(10,4))
plt.plot(x, y_norm, label="Espectro normalizado")
plt.scatter(x[spikes], y_norm[spikes], s=30)
plt.xlabel("Longitud de onda (nm)")
plt.ylabel("Absorción normalizada")
plt.title("Espectro normalizado (picos retirados)")
plt.grid(True)

plt.annotate(f"Pico: {peak_wl:.2f} nm",
             xy=(peak_wl, peak_val),
             xytext=(peak_wl, peak_val + 0.1),
             arrowprops=dict(arrowstyle="->"))

plt.tight_layout()
plt.show()


if mask_band.any():
    plt.figure(figsize=(10,4))
    plt.plot(xb, yb)
    plt.title("Zoom: 520–580 nm")
    plt.xlabel("Longitud de onda (nm)")
    plt.ylabel("Absorción normalizada")
    plt.grid(True)

    plt.annotate(f"Pico: {peak_wl2:.2f} nm",
                 xy=(peak_wl2, peak_val2),
                 xytext=(peak_wl2, peak_val2 + 0.1),
                 arrowprops=dict(arrowstyle="->"))

    plt.tight_layout()
    plt.show()


print(f"Pico total: {peak_wl:.2f} nm (normalizado={peak_val:.3f})")
if peak_wl2 is not None:
    print(f"Pico en 520–580 nm: {peak_wl2:.2f} nm (normalizado={peak_val2:.3f})")
