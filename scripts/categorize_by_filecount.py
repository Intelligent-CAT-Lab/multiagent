"""Categorize each baseline agent's RESOLVED instances by gold-patch file-count
bucket (1 / 2-3 / 4+), using SWE-bench_Pro-os/gold_patch_file_analysis.csv.

Handles the two baseline CSV schemas present:
  - icat_*.csv          : columns instance_id, resolved (0/1)
  - sweagent_*.csv      : columns metadata.instance_id, metadata.resolved (true/false)

For each agent, per bucket: resolved / total_in_bucket (solve rate).
"""
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.join(HERE, "..", "SWE-bench_Pro-os", "gold_patch_file_analysis.csv")

BUCKETS = ["1", "2-3", "4+"]


def bucket(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 3:
        return "2-3"
    return "4+"


def load_gold_buckets():
    m = {}
    with open(GOLD, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m[row["instance_id"]] = bucket(int(row["num_files_modified"]))
    return m


def parse_baseline(path):
    """Return dict instance_id -> resolved(bool)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "instance_id" in cols and "resolved" in cols:
            id_col, res_col = "instance_id", "resolved"
        elif "metadata.instance_id" in cols:
            id_col, res_col = "metadata.instance_id", "metadata.resolved"
        else:
            raise ValueError(f"Unknown schema in {path}: {cols}")
        for row in reader:
            iid = row[id_col]
            raw = str(row[res_col]).strip().lower()
            resolved = raw in ("1", "true", "yes", "resolved")
            out[iid] = resolved
    return out


def main():
    gold = load_gold_buckets()
    # total instances per bucket across the dataset
    bucket_totals = {b: 0 for b in BUCKETS}
    for b in gold.values():
        bucket_totals[b] += 1

    long_rows = []
    files = sorted(glob.glob(os.path.join(HERE, "*.csv")))
    files = [f for f in files if os.path.basename(f) != "agent_filecount_breakdown.csv"]

    print(f"Dataset bucket totals: "
          f"1={bucket_totals['1']}, 2-3={bucket_totals['2-3']}, "
          f"4+={bucket_totals['4+']} (gold-patch reference)\n")

    for path in files:
        agent = os.path.splitext(os.path.basename(path))[0]
        res = parse_baseline(path)

        # counts among instances we can map to a gold bucket
        resolved_by_bucket = {b: 0 for b in BUCKETS}
        seen_by_bucket = {b: 0 for b in BUCKETS}
        unmapped = 0
        total_resolved = 0
        for iid, ok in res.items():
            b = gold.get(iid)
            if b is None:
                unmapped += 1
                continue
            seen_by_bucket[b] += 1
            if ok:
                resolved_by_bucket[b] += 1
                total_resolved += 1

        print(f"== {agent} ==  (instances scored: {len(res)}, "
              f"resolved total: {total_resolved}, unmapped: {unmapped})")
        for b in BUCKETS:
            rr = resolved_by_bucket[b]
            seen = seen_by_bucket[b]
            rate = 100 * rr / seen if seen else 0
            print(f"   {b:<4}: {rr:>3} / {seen:<3} resolved  ({rate:5.1f}%)")
            long_rows.append({
                "agent": agent, "bucket": b,
                "resolved": rr, "scored_in_bucket": seen,
                "dataset_total_in_bucket": bucket_totals[b],
                "solve_rate_pct": round(rate, 1),
            })
        print()

    out_csv = os.path.join(HERE, "agent_filecount_breakdown.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["agent", "bucket", "resolved",
                                          "scored_in_bucket",
                                          "dataset_total_in_bucket",
                                          "solve_rate_pct"])
        w.writeheader()
        w.writerows(long_rows)
    print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
