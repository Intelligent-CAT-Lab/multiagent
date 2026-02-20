# Plan Manual Analysis

## Manual Evaluation of Generated Plans vs Gold Patches

For each of the 24 instances in `all_instance_plans.json`, we want to compare the generated plans against the gold patch from SWE-bench Verified dataset to assess plan quality.

## Data
- **Plans**: `all_instance_plans.json`
- **Gold patches**: `swebench_verified` (field: `golden_patch`)

## Per-Instance Checklist

For each instance, we may check the plans against the gold diff, e.g., 

| Metric | Scale | What to check |
|--------|-------|---------------|
| **Correct File?** | Yes / Partial / No | Does the plan mention all file(s) modified in the gold patch? |
| **Correct Function?** | Yes / Partial / No | Does the plan mention all function(s) changed in the gold patch? |
| **Correct Fix Direction?** | Yes / Partial / No | Does the plan's described fix match the spirit of the gold patch? |
| more   | ...  |                |