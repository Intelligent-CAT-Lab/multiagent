#!/usr/bin/env python3
"""Cross-check HF `repo_language` against the actual gold-patch code languages.

For every instance we have a gold patch for, we map the code files' extensions
to languages and compare the set against the HF repo_language. We report:
  - strict match  : repo_language appears among the patch's code-file languages
  - family match  : js/ts treated as one family (HF labels TS repos as "js")
  - mismatch      : patch has primary-language files but none match repo_language
  - no-signal     : patch touches no primary-language (.go/.py/.js/.ts) file

Outputs (baselines/):
  - language_consistency.csv : per-instance detail
  - prints a summary

"""
import os
import re
import csv
import sys
from collections import Counter, defaultdict

csv.field_size_limit(1 << 30)

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
SWE = os.path.join(EXP, "SWE-bench_Pro-os")
CACHE = os.path.join(HERE, "instance_language.csv")

DIFF_RE = re.compile(r'^diff --git a/.* b/(.*)$', re.M)

# file extension -> primary language (only the 4 dataset languages)
EXT_LANG = {
    ".go": "go",
    ".py": "python",
    ".js": "js", ".jsx": "js", ".mjs": "js", ".cjs": "js",
    ".ts": "ts", ".tsx": "ts",
}
FAMILY = {"js": "jsfamily", "ts": "jsfamily"}  # HF lumps TS repos under "js"


def ext(path):
    base = os.path.basename(path)
    return base[base.rfind('.'):].lower() if '.' in base else '(noext)'


def files_in_patch(patch):
    out = []
    for m in DIFF_RE.findall(patch or ""):
        if m not in out:
            out.append(m)
    return out


def load_gold_patches():
    patch = {}
    for fn in os.listdir(SWE):
        if fn.endswith("_eval_sample.csv"):
            for r in csv.DictReader(open(os.path.join(SWE, fn))):
                patch.setdefault(r["instance_id"], r.get("patch", ""))
    return patch


def load_lang_cache():
    if not os.path.isfile(CACHE):
        sys.exit("Missing instance_language.csv — run analyze_language.py first.")
    m = {}
    for r in csv.DictReader(open(CACHE)):
        m[r["instance_id"]] = (r["repo"], r["repo_language"])
    return m


def main():
    patch_of = load_gold_patches()
    lang_cache = load_lang_cache()

    rows = []
    cat = Counter()
    by_repolang = defaultdict(Counter)
    mismatches = []
    for iid, (repo, repo_lang) in sorted(lang_cache.items()):
        if iid not in patch_of:
            cat["no_gold_patch"] += 1
            rows.append({"instance_id": iid, "repo": repo, "repo_language": repo_lang,
                         "patch_langs": "", "dominant_patch_lang": "",
                         "verdict": "no_gold_patch"})
            continue
        files = files_in_patch(patch_of[iid])
        langs = [EXT_LANG[ext(f)] for f in files if ext(f) in EXT_LANG]
        lang_set = set(langs)
        dominant = Counter(langs).most_common(1)[0][0] if langs else ""
        if not lang_set:
            verdict = "no_signal"
        elif repo_lang in lang_set:
            verdict = "strict_match"
        elif FAMILY.get(repo_lang) and FAMILY.get(repo_lang) in {FAMILY.get(l) for l in lang_set}:
            verdict = "family_match(js<->ts)"
        else:
            verdict = "MISMATCH"
            mismatches.append((iid, repo, repo_lang, sorted(lang_set)))
        cat[verdict] += 1
        by_repolang[repo_lang][verdict] += 1
        rows.append({"instance_id": iid, "repo": repo, "repo_language": repo_lang,
                     "patch_langs": ",".join(sorted(lang_set)),
                     "dominant_patch_lang": dominant, "verdict": verdict})

    with open(os.path.join(HERE, "language_consistency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance_id", "repo", "repo_language",
                                          "patch_langs", "dominant_patch_lang", "verdict"])
        w.writeheader()
        w.writerows(rows)

    print(f"instances checked: {len(rows)}\n")
    print("=== verdict summary ===")
    for k, v in cat.most_common():
        print(f"  {v:4}  {k}")
    print("\n=== by repo_language (verdict breakdown) ===")
    for rl in sorted(by_repolang):
        print(f"  {rl:8} {dict(by_repolang[rl])}")
    print(f"\n=== hard MISMATCHES (patch has primary-lang files, none == repo_language): "
          f"{len(mismatches)} ===")
    for iid, repo, rl, ls in mismatches[:30]:
        print(f"  {repo:26} repo_language={rl:8} patch_langs={ls}  {iid[:40]}")
    print("\nWrote: language_consistency.csv")


if __name__ == "__main__":
    sys.exit(main())
