import pandas as pd
import matplotlib.pyplot as plt
import os

# Load your data
file_path = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_print1_t8.5\FvsD_print1_t8.5.xlsx"
save_path = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_print1_t8.5"
mid = 6.0

# --- Load Excel ---
df = pd.read_excel(file_path)

x = df["avg_disp[mm]"]
y = df["avg_force[N]"]

x = pd.to_numeric(df["avg_disp[mm]"], errors="coerce")
y = pd.to_numeric(df["avg_force[N]"], errors="coerce")

# --- Find where Iteration >= 12.5 ---
# (Assuming the first column is called 'Iteration')
split_idx = df.index[df["Iteration"] >= mid][0]

# --- Split into two segments ---
x1, y1 = x[1:split_idx], y[1:split_idx]
x2, y2 = x[split_idx - 1:], y[split_idx - 1:]   # overlap one point for continuity

# --- Plot ---
plt.figure(figsize=(10, 6))
plt.plot(x1, y1, label="Forward sweep (7->10mm)", 
         color="darkorange", marker=".", linestyle="solid")
plt.plot(x2, y2, label="Backward sweep (10mm->7mm)", 
         color="cornflowerblue", marker=".", linestyle="solid")

# Label each data point with (x, y)
for xi, yi in zip(x, y):
    plt.text(xi, yi, f"({xi:.3f}mm, {yi:.3f}N)", fontsize=7, ha="left", va="bottom")

plt.xlabel("Displacement (mm)")
plt.ylabel("Force (N)")
plt.title("FvsD_print1_t6.0")
plt.grid(True)
plt.legend()
plt.tight_layout()

# --- Save ---
plt.savefig(os.path.join(save_path, "t6_fullSweep_colored_labeled.png"), dpi=300)