"""
A/B Test Analysis: E-commerce Conversion Rate Experiment
=========================================================
Scenario: We tested two versions of a product page (A = control, B = variant)
to see if the new design increases purchase conversion rates.

Dataset: Simulated 10,000 user sessions over 30 days.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
import warnings

warnings.filterwarnings("ignore")

# ── Aesthetic config ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#2e3147",
    "axes.labelcolor": "#c8ccd8",
    "xtick.color": "#8a8fa8",
    "ytick.color": "#8a8fa8",
    "text.color": "#c8ccd8",
    "grid.color": "#2e3147",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "font.family": "monospace",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

COLOR_A = "#4f8ef7"   # blue  — control
COLOR_B = "#f76b4f"   # coral — variant
HIGHLIGHT = "#f7c94f" # gold  — highlights

# ── 1. Generate toy dataset ───────────────────────────────────────────────────
np.random.seed(42)

N = 10_000
group = np.random.choice(["A", "B"], size=N)

# True conversion rates: A=12%, B=15% (we expect B to win)
conversion_prob = np.where(group == "A", 0.12, 0.15)
converted = np.random.binomial(1, conversion_prob)

# Revenue per conversion (log-normal, slightly higher for B)
revenue = np.where(
    converted == 1,
    np.random.lognormal(mean=np.where(group == "A", 3.5, 3.6), sigma=0.8),
    0.0,
)

# Session duration in seconds (slightly longer for B due to new design)
duration = np.random.normal(
    loc=np.where(group == "A", 180, 195),
    scale=60
).clip(30, 600)

# Day of experiment (1–30)
day = np.random.randint(1, 31, size=N)

df = pd.DataFrame({
    "user_id": range(1, N + 1),
    "group": group,
    "converted": converted,
    "revenue": revenue.round(2),
    "session_duration_s": duration.round(1),
    "day": day,
})

print("=" * 60)
print("  A/B TEST ANALYSIS  —  E-commerce Conversion Experiment")
print("=" * 60)
print(f"\nTotal sessions: {N:,}")
print(df.groupby("group").agg(
    sessions=("user_id", "count"),
    conversions=("converted", "sum"),
    conversion_rate=("converted", "mean"),
    avg_revenue=("revenue", "mean"),
    total_revenue=("revenue", "sum"),
).round(4).to_string())

# ── 2. Statistical Tests ──────────────────────────────────────────────────────

a = df[df.group == "A"]
b = df[df.group == "B"]

# Chi-squared test on conversion rates
contingency = pd.crosstab(df.group, df.converted)
chi2, p_chi2, dof, _ = chi2_contingency(contingency)

# Two-proportion z-test (manual)
n_a, n_b = len(a), len(b)
p_a = a.converted.mean()
p_b = b.converted.mean()
p_pool = df.converted.mean()
se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
z_score = (p_b - p_a) / se
p_z = 2 * (1 - stats.norm.cdf(abs(z_score)))  # two-tailed

# Relative lift
lift = (p_b - p_a) / p_a * 100

# Revenue t-test (only converted users)
t_stat, p_rev = stats.ttest_ind(
    a[a.converted == 1].revenue,
    b[b.converted == 1].revenue,
)

print("\n── Statistical Results ──────────────────────────────────")
print(f"Conversion A: {p_a:.2%}   B: {p_b:.2%}")
print(f"Relative lift: {lift:+.1f}%")
print(f"Z-score: {z_score:.3f}   p-value: {p_z:.4f}")
print(f"Chi² stat: {chi2:.3f}   p-value: {p_chi2:.4f}")
print(f"Revenue t-test p-value (converted): {p_rev:.4f}")

alpha = 0.05
sig = "✅ SIGNIFICANT" if p_z < alpha else "❌ NOT SIGNIFICANT"
print(f"\nAt α={alpha}: {sig}")

# ── 3. Visualizations ─────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 12), facecolor="#0f1117")
fig.suptitle(
    "A/B Test Dashboard  —  E-commerce Conversion Experiment",
    fontsize=16, color="white", fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot 1: Conversion rate comparison (bar) ──
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(["Control (A)", "Variant (B)"], [p_a, p_b],
               color=[COLOR_A, COLOR_B], width=0.5, edgecolor="none")
ax1.set_title("Conversion Rate")
ax1.set_ylabel("Rate")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
for bar, val in zip(bars, [p_a, p_b]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
             f"{val:.2%}", ha="center", va="bottom", color=HIGHLIGHT, fontweight="bold")
ax1.set_ylim(0, max(p_a, p_b) * 1.25)
ax1.grid(axis="y")

# ── Plot 2: Cumulative conversion rate over time ──
ax2 = fig.add_subplot(gs[0, 1:])
for grp, color, label in [("A", COLOR_A, "Control A"), ("B", COLOR_B, "Variant B")]:
    gdf = df[df.group == grp].sort_values("day")
    cum = gdf.groupby("day")["converted"].mean().rolling(3, min_periods=1).mean()
    ax2.plot(cum.index, cum.values, color=color, linewidth=2.5, label=label)
ax2.set_title("Rolling 3-Day Conversion Rate Over Experiment")
ax2.set_xlabel("Day")
ax2.set_ylabel("Conversion Rate")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax2.legend(framealpha=0.2)
ax2.grid()

# ── Plot 3: Revenue distribution (KDE) ──
ax3 = fig.add_subplot(gs[1, :2])
rev_a = a[a.converted == 1].revenue
rev_b = b[b.converted == 1].revenue
sns.kdeplot(rev_a, ax=ax3, color=COLOR_A, fill=True, alpha=0.35, label=f"A  μ=${rev_a.mean():.2f}")
sns.kdeplot(rev_b, ax=ax3, color=COLOR_B, fill=True, alpha=0.35, label=f"B  μ=${rev_b.mean():.2f}")
ax3.axvline(rev_a.mean(), color=COLOR_A, linestyle="--", linewidth=1.5)
ax3.axvline(rev_b.mean(), color=COLOR_B, linestyle="--", linewidth=1.5)
ax3.set_title("Revenue per Conversion (KDE)")
ax3.set_xlabel("Revenue ($)")
ax3.legend(framealpha=0.2)
ax3.grid()

# ── Plot 4: Funnel / stacked bar ──
ax4 = fig.add_subplot(gs[1, 2])
categories = ["Control (A)", "Variant (B)"]
conv   = [a.converted.sum(), b.converted.sum()]
noconv = [n_a - conv[0], n_b - conv[1]]
ax4.bar(categories, noconv, color=["#2a3560", "#5c2a20"], label="No Conversion")
ax4.bar(categories, conv, bottom=noconv, color=[COLOR_A, COLOR_B], label="Converted")
ax4.set_title("Session Outcomes")
ax4.set_ylabel("Sessions")
ax4.legend(framealpha=0.2, fontsize=9)
ax4.grid(axis="y")

# ── Plot 5: Session duration boxplot ──
ax5 = fig.add_subplot(gs[2, :2])
data_dur = [a.session_duration_s, b.session_duration_s]
bp = ax5.boxplot(data_dur, patch_artist=True, widths=0.4,
                 medianprops=dict(color=HIGHLIGHT, linewidth=2))
for patch, color in zip(bp["boxes"], [COLOR_A, COLOR_B]):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
for element in ["whiskers", "caps", "fliers"]:
    for item in bp[element]:
        item.set_color("#555a70")
ax5.set_xticks([1, 2])
ax5.set_xticklabels(["Control (A)", "Variant (B)"])
ax5.set_title("Session Duration Distribution")
ax5.set_ylabel("Duration (seconds)")
ax5.grid(axis="y")

# ── Plot 6: Stats summary card ──
ax6 = fig.add_subplot(gs[2, 2])
ax6.set_axis_off()
summary = [
    ("Metric", "Value"),
    ("", ""),
    ("Conv. A", f"{p_a:.2%}"),
    ("Conv. B", f"{p_b:.2%}"),
    ("Lift", f"{lift:+.1f}%"),
    ("Z-score", f"{z_score:.3f}"),
    ("p-value", f"{p_z:.4f}"),
    ("α = 0.05", "✅ SIG" if p_z < alpha else "❌ NS"),
    ("", ""),
    ("Rev A μ", f"${rev_a.mean():.2f}"),
    ("Rev B μ", f"${rev_b.mean():.2f}"),
]
y_pos = 0.98
for key, val in summary:
    color = HIGHLIGHT if key in ("Lift", "α = 0.05") else "#c8ccd8"
    ax6.text(0.05, y_pos, key, transform=ax6.transAxes,
             fontsize=10, color="#8a8fa8", va="top")
    ax6.text(0.6, y_pos, val, transform=ax6.transAxes,
             fontsize=10, color=color, va="top", fontweight="bold")
    y_pos -= 0.08

ax6.set_title("Summary", pad=8)
ax6.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax6.transAxes,
                              facecolor="#1a1d27", edgecolor="#2e3147", linewidth=1.5))

plt.savefig("ab_test_results.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
print("\n📊 Chart saved to ab_test_results.png")
plt.show()
