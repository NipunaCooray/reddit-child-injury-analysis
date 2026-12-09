#!/usr/bin/env python3
"""
Human-model agreement for Phase 2: the coder's final submitted coding against the model run.

  python src/extract/agreement.py --human ~/Downloads/submitted_coding_deeptier.json \
      --model data/interim/confirmed_events_n1237_extractions_sol_v16.jsonl

--human takes the Progress tab's "Download submitted coding" file, or a full Admin backup
(pass --sample to pick the sample). Per the design (HAND_REVIEW, README):
  - injury_event_check is compared over every coded post;
  - every other field only over posts the human coding treats as events, i.e. not in
    HUMAN_SKIP_VALUES (near misses and unclear posts are coded in full, so they count).

Enumerated fields are compared on the value with not_stated as its own category: percentage
agreement, Cohen's kappa (95% bootstrap CI over posts) and PABAK, with k = the field's value
list plus not_stated. help_seeking (multi-valued) is compared on the exact set and per value.
Free-text fields get presence agreement (coded vs not_stated) and quote overlap only; whether
two texts mean the same thing is the study lead's judgement, recorded in review_sheet.csv.
Quote precision and recall are word-token overlap where both coded the field with a quote:
precision = shared / model tokens, recall = shared / human tokens, pooled over posts.

Writes into reports/agreement/<sample>/ (git-ignored). The CSVs are UTF-8 with a BOM so Excel
reads them correctly. A run refuses to start if review_sheet.csv there already has a verdict or note.
  summary.txt            what is printed
  field_agreement.csv    one row per field
  event_check_matrix.csv injury_event_check, human rows x model columns
  help_seeking_values.csv per-value agreement for help_seeking
  review_sheet.csv       every disagreement and every coded free-text pair, with blank
                         verdict columns for the study lead
"""

import argparse, csv, json, random, re
from collections import Counter
from pathlib import Path

from common import find_repo_root, load_jsonl
from schema import (FIELDS, VOCAB, AUDIT_FIELD, HUMAN_SKIP_VALUES, MULTI_VALUED,
                    SCHEMA_VERSION, field_type)

NS = "not_stated"
IN_SCOPE_EVENT = {"actual_injury_event", "suspected_injury_event"}
BOOT_REPS, BOOT_SEED = 2000, 2026

def load_human(path: Path, sample: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "collections" in data:     # full backup
        rows = [c for c in data["collections"]["codes"].values()
                if c.get("state") == "submitted" and (not sample or c.get("sample") == sample)]
        return {c["post_id"]: {"schema_version": c.get("schema_version"), "fields": c["fields"]} for c in rows}
    return {r["post_id"]: r for r in data if not sample or r.get("sample") == sample}

def norm(cell, multi=False):
    """(value, quote) with not_stated as the value when the field is not coded."""
    cell = cell or {}
    v = cell.get("value")
    quote = (cell.get("quote") if "quote" in cell else cell.get("evidence_span")) or ""
    if cell.get("status", NS) == NS or v in (None, "", []):
        return (frozenset() if multi else NS), ""
    if multi:
        return frozenset(v if isinstance(v, list) else [v]), quote
    return (v.strip() if isinstance(v, str) else v), quote

def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan")
    po = sum(a == b for a, b in pairs) / n
    ha, mb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ha[c] * mb[c] for c in ha) / (n * n)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))

def kappa_ci(pairs):
    if len(pairs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(BOOT_SEED)
    ks = sorted(k for k in (kappa([rng.choice(pairs) for _ in pairs])[1] for _ in range(BOOT_REPS)) if k == k)
    if len(ks) < BOOT_REPS * 0.9:     # too many resamples with no variation to quote an interval
        return float("nan"), float("nan")
    return ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]

def pabak(po, k):
    return (k * po - 1) / (k - 1) if k > 1 else float("nan")

def tokens(s):
    return Counter(re.findall(r"[a-z0-9']+", s.lower()))

def overlap(qpairs):
    shared = hum = mod = 0
    for h, m in qpairs:
        th, tm = tokens(h), tokens(m)
        shared += sum((th & tm).values()); hum += sum(th.values()); mod += sum(tm.values())
    return (shared / mod if mod else float("nan")), (shared / hum if hum else float("nan"))

def rulings_in(sheet: Path) -> int:
    """Rows of an existing review sheet with a verdict or note filled in (0 if there is no sheet)."""
    if not sheet.is_file():
        return 0
    with open(sheet, newline="", encoding="utf-8-sig") as fp:
        return sum(1 for r in csv.DictReader(fp) if (r.get("verdict") or "").strip() or (r.get("note") or "").strip())

def fmt(x, d=2):
    return "" if x != x else f"{x:.{d}f}"

def show(v):
    return "|".join(sorted(v)) if isinstance(v, frozenset) else ("" if v == NS else str(v))

def main():
    repo_root = find_repo_root(Path(__file__).resolve())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", required=True, help="submitted_coding_<sample>.json, or a full backup")
    ap.add_argument("--model", required=True, help="*_extractions.jsonl from the model run")
    ap.add_argument("--sample", default="deeptier", help="Sample name in the coding app (default: deeptier)")
    ap.add_argument("--posts", default=None, help="Sample .jsonl, for titles in the review sheet (optional)")
    ap.add_argument("--outdir", default=None, help="Default: reports/agreement/<sample>/")
    args = ap.parse_args()

    human = load_human(Path(args.human).expanduser().resolve(), args.sample)
    model = {r["id"]: r for r in load_jsonl(Path(args.model).expanduser().resolve())}
    titles = {}
    if args.posts:
        titles = {r["id"]: r.get("title", "") for r in load_jsonl(Path(args.posts).expanduser().resolve())}
    out_dir = Path(args.outdir).expanduser().resolve() if args.outdir else repo_root / "reports" / "agreement" / args.sample
    out_dir.mkdir(parents=True, exist_ok=True)
    ruled = rulings_in(out_dir / "review_sheet.csv")
    if ruled:
        raise SystemExit(f"{out_dir / 'review_sheet.csv'} has {ruled} rows with a verdict or note; "
                         "nothing was written. Choose another --outdir, or move that sheet first.")

    lines = []
    def say(s=""):
        print(s); lines.append(s)

    missing = sorted(set(human) - set(model))
    ids = sorted(set(human) & set(model))
    if not ids:
        raise SystemExit("No post is in both the human coding and the model run.")
    say(f"Human coding: {len(human)} submitted posts (sample {args.sample}); model run: {len(model)} posts; compared: {len(ids)}")
    if missing:
        say(f"[warn] {len(missing)} coded posts not in the model run: {', '.join(missing)}")
    hv = Counter(human[i].get("schema_version") for i in ids)
    mv = Counter(model[i].get("extraction_schema_version") for i in ids)
    if set(hv) != {SCHEMA_VERSION} or set(mv) != {SCHEMA_VERSION}:
        say(f"[warn] schema versions differ from {SCHEMA_VERSION}: human {dict(hv)}, model {dict(mv)}")
    bad = [i for i in ids if not model[i].get("parse_ok", True)]
    if bad:
        say(f"[warn] {len(bad)} posts with a model parse error are compared as all not_stated: {', '.join(bad)}")

    def get(src, i, f):
        return norm((human[i]["fields"] if src == "h" else model[i]["fields"]).get(f), f in MULTI_VALUED)

    # ---- injury_event_check over every post
    ev = [(get("h", i, AUDIT_FIELD)[0], get("m", i, AUDIT_FIELD)[0]) for i in ids]
    cats = list(VOCAB[AUDIT_FIELD])
    po, k = kappa(ev); lo, hi = kappa_ci(ev)
    say(f"\n{AUDIT_FIELD} (all {len(ids)} posts)")
    say(f"  five values:  agreement {po:.1%}, kappa {fmt(k)} (95% CI {fmt(lo)} to {fmt(hi)}), PABAK {fmt(pabak(po, len(cats)))}")
    ev2 = [(a in IN_SCOPE_EVENT, b in IN_SCOPE_EVENT) for a, b in ev]
    po2, k2 = kappa(ev2); lo2, hi2 = kappa_ci(ev2)
    say(f"  in-scope event (actual or suspected) vs not:  agreement {po2:.1%}, kappa {fmt(k2)} (95% CI {fmt(lo2)} to {fmt(hi2)}), PABAK {fmt(pabak(po2, 2))}")
    conf = Counter(ev)
    say("  human (rows) x model (columns): " + ", ".join(f"{c[:12]}" for c in cats))
    for a in cats:
        say(f"  {a:<24}" + "".join(f"{conf[(a, b)]:>6}" for b in cats))
    with open(out_dir / "event_check_matrix.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["human \\ model"] + cats + ["total"])
        for a in cats:
            w.writerow([a] + [conf[(a, b)] for b in cats] + [sum(conf[(a, b)] for b in cats)])
        w.writerow(["total"] + [sum(conf[(a, b)] for a in cats) for b in cats] + [len(ev)])

    # ---- other fields over posts the human coding treats as events
    fids = [i for i in ids if get("h", i, AUDIT_FIELD)[0] not in HUMAN_SKIP_VALUES]
    leaks = [i for i in ids if i not in fids and any(get("h", i, f)[0] not in (NS, frozenset()) for _, _, f in FIELDS if f != AUDIT_FIELD)]
    if leaks:
        say(f"[warn] {len(leaks)} human non-events have other fields coded (skip rule): {', '.join(leaks)}")
    say(f"\nOther fields: {len(fids)} posts the human coding treats as events")
    say(f"{'field':<24}{'type':>7}{'agree':>8}{'kappa':>7}{'95% CI':>14}{'PABAK':>7}{'H coded':>9}{'M coded':>9}{'both':>6}{'same|both':>10}{'quote P':>9}{'quote R':>9}")

    rows, sheet = [], []
    for phase, cell, f in FIELDS:
        if f == AUDIT_FIELD:
            continue
        t = field_type(f)
        hm = {i: (get("h", i, f), get("m", i, f)) for i in fids}
        empty = frozenset() if t == "multi_enum" else NS
        hc = sum(h[0] != empty for h, _ in hm.values()); mc = sum(m[0] != empty for _, m in hm.values())
        both = [i for i, (h, m) in hm.items() if h[0] != empty and m[0] != empty]
        pres = [(h[0] != empty, m[0] != empty) for h, m in hm.values()]
        ppo, pk = kappa(pres)
        qp, qr = overlap([(hm[i][0][1], hm[i][1][1]) for i in both if hm[i][0][1] and hm[i][1][1]])
        row = {"phase": phase, "cell": cell, "field": f, "type": t, "n_posts": len(fids),
               "human_coded": hc, "model_coded": mc, "both_coded": len(both),
               "coded_agreement": fmt(ppo, 3), "coded_kappa": fmt(pk, 3),
               "agreement": "", "kappa": "", "kappa_ci_low": "", "kappa_ci_high": "", "pabak": "", "pabak_k": "",
               "same_value_when_both_coded": "",
               "quote_precision": fmt(qp, 3), "quote_recall": fmt(qr, 3)}
        if t != "text":
            pairs = [(h[0], m[0]) for h, m in hm.values()]
            po, kp = kappa(pairs); lo, hi = kappa_ci(pairs); kk = len(VOCAB[f]) + 1
            same = sum(hm[i][0][0] == hm[i][1][0] for i in both)
            row.update(agreement=fmt(po, 3), kappa=fmt(kp, 3), kappa_ci_low=fmt(lo, 3), kappa_ci_high=fmt(hi, 3),
                       pabak=fmt(pabak(po, kk), 3), pabak_k=kk, same_value_when_both_coded=f"{same}/{len(both)}")
            say(f"{f:<24}{t[:7]:>7}{po:>8.0%}{fmt(kp):>7}{('(' + fmt(lo) + ', ' + fmt(hi) + ')'):>14}{fmt(pabak(po, kk)):>7}"
                f"{hc:>9}{mc:>9}{len(both):>6}{f'{same}/{len(both)}':>10}{fmt(qp):>9}{fmt(qr):>9}")
        else:
            say(f"{f:<24}{'text':>7}{'':>8}{'':>7}{'':>14}{'':>7}{hc:>9}{mc:>9}{len(both):>6}{'':>10}{fmt(qp):>9}{fmt(qr):>9}")
        rows.append(row)
        for i, (h, m) in hm.items():
            if (h[0] == empty and m[0] == empty) or (t != "text" and h[0] == m[0]):
                continue
            sheet.append({"post_id": i, "title": titles.get(i, ""), "field": f, "type": t,
                          "human_value": show(h[0]), "human_quote": h[1], "model_value": show(m[0]), "model_quote": m[1],
                          "difference": "coded by one only" if empty in (h[0], m[0]) else ("value" if t != "text" else "compare text"),
                          "verdict": "", "note": ""})

    say("\nagree, kappa and PABAK count not_stated as a category; 'same|both' is value agreement where both coded the field.")
    say("Free-text fields: compare the values by hand in review_sheet.csv (verdict column).")

    # ---- help_seeking per value
    hs = "help_seeking"
    hsp = [(get("h", i, hs)[0], get("m", i, hs)[0]) for i in fids]
    jac = [len(a & b) / len(a | b) for a, b in hsp if a | b]
    say(f"\n{hs}: exact set agreement {sum(a == b for a, b in hsp)}/{len(hsp)}, mean Jaccard where either coded {fmt(sum(jac) / len(jac) if jac else float('nan'))}")
    with open(out_dir / "help_seeking_values.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["value", "human", "model", "both", "agreement", "kappa", "pabak"])
        for v in VOCAB[hs]:
            bp = [(v in a, v in b) for a, b in hsp]
            po, kp = kappa(bp)
            w.writerow([v, sum(a for a, _ in bp), sum(b for _, b in bp), sum(a and b for a, b in bp), fmt(po, 3), fmt(kp, 3), fmt(pabak(po, 2), 3)])

    ev_sheet = [{"post_id": i, "title": titles.get(i, ""), "field": AUDIT_FIELD, "type": "enum",
                 "human_value": a, "human_quote": get("h", i, AUDIT_FIELD)[1], "model_value": b, "model_quote": get("m", i, AUDIT_FIELD)[1],
                 "difference": "value", "verdict": "", "note": ""} for i, (a, b) in zip(ids, ev) if a != b]
    with open(out_dir / "field_agreement.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out_dir / "review_sheet.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list((ev_sheet + sheet)[0]) if ev_sheet + sheet else ["post_id"])
        w.writeheader(); w.writerows(ev_sheet + sheet)
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"\nWrote {out_dir}/: summary.txt, field_agreement.csv, event_check_matrix.csv, help_seeking_values.csv, "
        f"review_sheet.csv ({len(ev_sheet) + len(sheet)} rows)")

if __name__ == "__main__":
    main()
