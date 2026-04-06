# A/B Test Project — VS Code + Python Setup

## Quick Start

```bash
# 1. Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the analysis
python ab_test.py
```

## What This Does

Simulates a **10,000-session e-commerce A/B test** comparing:
- **Control (A):** Original product page — 12% conversion rate
- **Variant (B):** Redesigned page — 15% conversion rate

### Statistical Tests Used
- **Two-proportion Z-test** — checks if conversion rate difference is significant
- **Chi-squared test** — independence test on the contingency table
- **Welch's t-test** — compares revenue per conversion between groups

### Visualizations Produced (`ab_test_results.png`)
1. Conversion rate bar chart
2. Rolling conversion rate over 30-day experiment
3. Revenue distribution (KDE) per group
4. Session outcome funnel (stacked bar)
5. Session duration boxplot
6. Stats summary card

## Project Structure
```
ab_test_project/
├── ab_test.py          # Main analysis script
├── requirements.txt    # Python dependencies
├── README.md
└── ab_test_results.png # Generated after running
```

## Extending This Project
- Swap the simulated data for a real CSV: `df = pd.read_csv("your_data.csv")`
- Add Bayesian A/B testing with `pymc` or `scipy.stats.beta`
- Turn it into a Jupyter notebook (`.ipynb`) for interactive exploration
