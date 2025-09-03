# Visualization Scripts

Simple visualization tools for analyzing experiment results.

## Available Scripts

### 1. plot_percentage_correct.py
Creates a line graph showing the overall percentage of correct decisions across epochs.

**Usage:**
```bash
python viz/plot_percentage_correct.py experiments/20250820_200934
```

**Output:**
- Saves a PNG chart to `experiments/[experiment_id]/percentage_correct_plot.png`
- Shows overall percentage correct for each epoch with value labels
- Useful for tracking aggregate performance improvement across epochs

### 2. plot_by_decision_type.py
Creates a line graph showing percentage correct broken down by decision type (approve/reject/escalate).

**Usage:**
```bash
python viz/plot_by_decision_type.py experiments/20250820_200934
```

**Output:**
- Saves a PNG chart to `experiments/[experiment_id]/decision_type_plot.png`
- Shows three lines: one for each decision type
- Prints per-epoch statistics to console
- Highlights if agent has systematic failures (e.g., 0% escalate success)
- Essential for identifying which decision types need improvement

## Requirements

- Python 3.8+
- Dependencies from parent project (`uv sync` in parent directory)
- matplotlib (installed via uv)

## Removed Scripts

The following scripts were removed as part of the metrics simplification (RES-37):
- `analyze_correctness.py` - Redundant with percentage plot
- `analyze_reasoning.py` - Reasoning is now text, not numeric  
- `compare_metrics.py` - No longer comparing multiple numeric metrics
- `plot_metrics.py` - Replaced by plot_percentage_correct.py

These scripts relied on numeric metrics (0-10 scales) that have been replaced with:
- `correct`: boolean (true/false)
- `reasoning`: text analysis of what worked/didn't work