#!/usr/bin/env python
"""Repair the column shift in live_paper_trade_log_exp3.csv.

The live bot used to append rows with `mode="a", header=False` without
reindexing to the file's header. Because `_exit_trade` passes
`..., vix, slippage, body_ratio, note` while the CSV header is
`..., vix, note, slippage, body_ratio`, every row written between the
schema change and the fix landed as:

    note       <- slippage cost (a number, e.g. 52.0)
    slippage   <- body_ratio     (e.g. 0.77)
    body_ratio <- the note text  (e.g. "restored stale position ...")

P&L columns (entry_premium .. balance) are NOT affected, so the 10 Dec
A/B comparison does not depend on this repair.

Usage
  python repair_trade_log.py [--csv PATH] [--apply]

Dry run by default: prints what would change and writes nothing.
--apply rewrites the file and keeps a timestamped .bak next to it.
"""
import argparse
import os
import shutil
import sys
from datetime import datetime

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE, "live_paper_trade_log_exp3.csv")

# Rows whose `note` is numeric were written by the buggy append.
def _looks_shifted(row) -> bool:
    note = row.get("note")
    if note is None or (isinstance(note, float) and pd.isna(note)):
        return False
    try:
        float(note)
    except (TypeError, ValueError):
        return False        # a real note string -> row is fine
    return True


def repair(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rotate note/slippage/body_ratio back into place for shifted rows."""
    # The file stores these three columns with mixed types (a numeric note is
    # exactly the corruption we are fixing), so force object dtype before writing
    # text into a column pandas inferred as float.
    out = df.copy()
    for col in ("note", "slippage", "body_ratio"):
        out[col] = out[col].astype(object)

    fixed = 0
    for i, row in df.iterrows():
        if not _looks_shifted(row):
            continue
        note = row.get("note")             # actually the slippage cost
        slippage = row.get("slippage")     # actually the body ratio
        body_ratio = row.get("body_ratio")  # actually the note text

        blank = body_ratio is None or (isinstance(body_ratio, float)
                                       and pd.isna(body_ratio))
        out.at[i, "note"] = "" if blank else str(body_ratio)
        out.at[i, "slippage"] = 0.0 if pd.isna(slippage) else float(note)
        out.at[i, "body_ratio"] = float("nan") if pd.isna(slippage) else float(slippage)
        fixed += 1
    return out, fixed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--apply", action="store_true",
                    help="write the repaired CSV (default: dry run)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"error: {args.csv} not found")
        return 1

    df = pd.read_csv(args.csv)
    missing = [c for c in ("note", "slippage", "body_ratio")
               if c not in df.columns]
    if missing:
        print(f"error: {args.csv} has no {', '.join(missing)} column; nothing to do")
        return 1

    fixed_df, fixed = repair(df)
    print(f"{args.csv}: {len(df)} rows, {fixed} shifted")
    if fixed:
        shifted_idx = [i for i, r in df.iterrows() if _looks_shifted(r)]
        print(fixed_df.loc[shifted_idx,
                           ["entry_time", "note", "slippage", "body_ratio"]]
              .to_string())
    else:
        print("nothing to repair")

    if not args.apply:
        print("\ndry run - pass --apply to write the file (a .bak is kept)")
        return 0

    backup = f"{args.csv}.{datetime.now():%Y%m%d-%H%M%S}.bak"
    shutil.copy2(args.csv, backup)
    fixed_df.to_csv(args.csv, index=False, encoding="utf-8")
    print(f"\napplied; backup at {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())