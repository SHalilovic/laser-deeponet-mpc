"""Fig. 2: temperature-dependent specific heat, thermal conductivity and density of 304 stainless steel, the
correlations of legacy/material_properties.py used by the reference model. Output: 304steel_thermal_properties.pdf."""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))
from _paths import OUT                                               # noqa: E402
from material_properties import C_304steel_vec, k_304steel_vec, rho_304steel_vec   # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13, "mathtext.fontset": "cm"})
T = np.linspace(250.0, 1800.0, 600)
C_BLUE, C_ORANGE, C_GREEN, C_PURPLE = ((30 / 255, 100 / 255, 220 / 255), (235 / 255, 90 / 255, 20 / 255),
                                       (20 / 255, 130 / 255, 60 / 255), (120 / 255, 60 / 255, 190 / 255))
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, f, title, lab, c in ((axs[0], C_304steel_vec, r"Specific heat $C_p(T)$", r"$C_p$ (J/kg$\cdot$K)", C_ORANGE),
                             (axs[1], k_304steel_vec, r"Thermal conductivity $k(T)$", r"$k$ (W/m$\cdot$K)", C_GREEN),
                             (axs[2], rho_304steel_vec, r"Density $\rho(T)$", r"$\rho$ (kg/m$^3$)", C_BLUE)):
    ax.plot(T, f(T), color=c, linewidth=2)
    ax.axvline(293.15, color="0.4", linestyle="--", linewidth=1, label=r"$T_0 = 293$ K")
    ax.axvline(800.0, color=C_PURPLE, linestyle="--", linewidth=1, label=r"$T_{\max}^{\lim} = 800$ K")
    ax.set_title(title)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(lab)
    ax.grid(True, alpha=0.4)
axs[0].legend(loc="lower right", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "304steel_thermal_properties.pdf", bbox_inches="tight")
print("written", OUT / "304steel_thermal_properties.pdf")
