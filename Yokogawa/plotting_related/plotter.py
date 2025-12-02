import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re

# -------------------- Config --------------------
file_path = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_secondFlex8.88_t1.0\FvsD_secondFlex8.88_t1.0.xlsx"
save_path = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_secondFlex8.88_t1.0"
mid = 7.0          # displacement split [mm]
fit = True # draw fit lines if True
label_pts = False # label each data point on plot
# ------------------------------------------------


# Extract identifier automatically: the text after "FvsD_"
match = re.search(r"FvsD_([^\\\/]+)", file_path)
if match:
    flex_id = match.group(1).replace(".xlsx", "")
else:
    flex_id = "Flexure"

print(f"Detected flexure ID: {flex_id}")

os.makedirs(save_path, exist_ok=True)


def r2(x, y, m, b):
    y_pred = m * x + b
    ss_res = np.sum((y - y_pred)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    return 1 - ss_res/ss_tot if ss_tot != 0 else np.nan


# --- Load Excel ---
df = pd.read_excel(file_path)
x_all = pd.to_numeric(df["avg_disp[mm]"], errors="coerce").to_numpy()
y_all = pd.to_numeric(df["avg_force[N]"], errors="coerce").to_numpy()
iteration = pd.to_numeric(df["Iteration"], errors="coerce").to_numpy()


# --- Split using displacement threshold ---
# --- Split using Iteration threshold (include turning point in BOTH sweeps) ---
idx = np.where(iteration >= mid)[0]
if idx.size == 0:
    raise ValueError(f"No row found with Iteration >= {mid}. "
                     "Check the 'Iteration' values in the file.")
split_idx = int(idx[0])  # first row at/after the chosen Iteration

# Forward: rows 0..split_idx   (turning point included)
# Backward: rows split_idx..end (turning point included)
x_fwd, y_fwd = x_all[:split_idx+1], y_all[:split_idx+1]
x_bwd, y_bwd = x_all[split_idx:],   y_all[split_idx:]

# --- Linear fits ---
m_fwd, b_fwd = np.polyfit(x_fwd, y_fwd, 1)
m_bwd, b_bwd = np.polyfit(x_bwd, y_bwd, 1)
r2_fwd = r2(x_fwd, y_fwd, m_fwd, b_fwd)
r2_bwd = r2(x_bwd, y_bwd, m_bwd, b_bwd)


# Save fits to txt named with flex_id
txt_file = os.path.join(save_path, f"{flex_id}_fitResults.txt")
with open(txt_file, "w", encoding="utf-8") as f:
    f.write(f"Flexure ID: {flex_id}\nSplit at >= {mid} mm displacement\n\n")
    f.write(f"FORWARD sweep:\n y = {m_fwd:.6f} x + {b_fwd:.6f}\n R^2 = {r2_fwd:.6f}\n")
    f.write(f" slope = {m_fwd:.6f} N/mm\n\n")
    f.write(f"BACKWARD sweep:\n y = {m_bwd:.6f} x + {b_bwd:.6f}\n R^2 = {r2_bwd:.6f}\n")
    f.write(f" slope = {m_bwd:.6f} N/mm\n")
print(f"Fit results saved: {txt_file}")


# --- Plot ---
plt.figure(figsize=(10,6))
plt.grid(True)

plt.plot(x_fwd, y_fwd, "o-", color="darkorange", label="Forward sweep")
plt.plot(x_bwd, y_bwd, "o-", color="cornflowerblue", label="Backward sweep")

if label_pts:
    for xi, yi in zip(x_all, y_all):
        plt.text(xi, yi, f"({xi:.3f}, {yi:.3f})", fontsize=7)

# Show the fitted equation in the legend
label_fwd = f"Forward sweep (slope = {m_fwd:.3f} N/mm, R² = {r2_fwd:.3f})"
label_bwd = f"Backward sweep (slope = {m_bwd:.3f} N/mm, R² = {r2_bwd:.3f})"
plt.plot(x_fwd, y_fwd, "o-", color="darkorange", label=label_fwd)
plt.plot(x_bwd, y_bwd, "o-", color="cornflowerblue", label=label_bwd)

# Optional plot of dashed regression lines
if fit:
    xf = np.linspace(x_fwd.min(), x_fwd.max(), 200)
    xb = np.linspace(x_bwd.min(), x_bwd.max(), 200)
    plt.plot(xf, m_fwd * xf + b_fwd, "--", color="orange", linewidth=2)
    plt.plot(xb, m_bwd * xb + b_bwd, "--", color="cornflowerblue", linewidth=2)


plt.xlabel("Displacement (mm)")
plt.ylabel("Force (N)")
# Use flex_id in the title
plt.title(f"{flex_id}: Force vs Displacement")
legend = plt.legend(frameon=True, fontsize=10, loc="upper left", borderpad=1)
legend.get_frame().set_edgecolor("black")
legend.get_frame().set_linewidth(1.2)
plt.tight_layout()
plt.tight_layout()


# Save plot with flex_id in name
png_file = os.path.join(save_path, f"{flex_id}_FvsD_plot_fit{fit}.png")
plt.savefig(png_file, dpi=300)
plt.close()
print(f"Plot saved: {png_file}")