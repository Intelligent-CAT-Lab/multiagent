# Plan Manual Analysis

## Manual Evaluation of Generated Plans vs Gold Patches

For each of the 24 instances in `all_instance_plans.json`, we want to assess the quality of generated plans.

## Data
- **Plans**: `all_instance_plans.json`
- **Gold patches**: `swebench_verified` (field: `golden_patch`)

## Per-Instance Checklist

For each instance, we may check the plans against the gold diff and the issue description, e.g., 

| Metric | Scale | What to check |
|--------|-------|---------------|
| **Correct File?** | Yes / Partial / No | Does the plan mention all file(s) modified in the gold patch? Does the plan mention all file(s) included in the issue description? |
| **Correct Function?** | Yes / Partial / No | Does the plan mention all function(s) changed in the gold patch? Does the plan mention all function(s) included in the issue? |
| **Correct Fix Direction?** | Yes / Partial / No | Does the plan match the idea of the gold patch? Does the plan match some hints in the issue description?|
| more   | ...  |                |