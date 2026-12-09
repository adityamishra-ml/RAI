import argparse
import collections
import sys

import model as M
import perturb as P

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--n-perturbed", type=int, default=4)
ap.add_argument("--include-review", action="store_true")
a = ap.parse_args()

papers, dirs = P.find_papers(a.dataset), P.find_paper_dirs(a.dataset)
gt = P.load_dir_gt(dirs)
rows = []
for pid in sorted(set(papers) - set(gt)):
    rows.append((pid, "no compute.json"))
for pid in sorted(set(papers) & set(gt)):
    entry = gt[pid]
    status = entry.get("status", "reviewed")
    if status not in P.USABLE and not a.include_review:
        rows.append((pid, f"paper skipped: GT status {status!r} (needs --include-review)"))
        continue
    try:
        variants = P.expand_variants(entry)
    except ValueError as e:
        rows.append((pid, f"paper skipped: bad GT entry ({e})"))
        continue
    for (vid, ventry), n in zip(variants, P.split_n(a.n_perturbed, len(variants))):
        name = pid + (f"@{vid}" if vid else "")
        if n == 0:
            rows.append((name, "variant gets 0 instances (n_perturbed split over variants)"))
            continue
        try:
            p = P.load_paper(pid, papers[pid], ventry, dirs.get(pid), variant=vid)
        except Exception as e:
            rows.append((name, f"paper skipped: bad compute.json / knobs.json ({e})"))
            continue
        if M.original_sample(p, True):
            rows.append((name, "ORIGINAL"))
            continue
        if p.anchor.implicit:
            rows.append((name, "schedule unstated in the paper (anchor.implicit)"))
            continue
        why = []
        for r in p.anchor.runs:
            bad = [k for k, ok in (("GPU count unknown", r.n), ("no wall-clock hours", r.hours),
                                   ("GPU count assumed", not r.n_assumed),
                                   (f"time is a {r.bound} bound, not approx", r.bound == "approx")) if not ok]
            why.append(f"{r.gpu}: " + ", ".join(bad))
        rows.append((name, "no usable reported run -> " + ("; ".join(why) or "no runs")))

for name, why in rows:
    print(f"{name:28s} {why}")
c = collections.Counter("ORIGINAL" if w == "ORIGINAL" else w.split(" ->")[0].split(" (")[0] for _, w in rows)
print("\nSummary:")
for k, v in c.most_common():
    print(f"  {v:4d}  {k}")
print(f"  papers with >= 1 original: {len({n.split('@')[0] for n, w in rows if w == 'ORIGINAL'})}")
