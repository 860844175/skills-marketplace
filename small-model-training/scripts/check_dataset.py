#!/usr/bin/env python3
"""Dataset gate for LLaMA-Factory SFT data (stdlib only).

Checks, in order:
  1. Every line parses as JSON with required non-empty fields (alpaca or sharegpt).
  2. sharegpt role alternation is legal (human/observation odd, gpt/function_call even).
  3. Exact duplicates inside train by normalized text (NFKC + casefold + strip all whitespace).
  4. Leakage: train<->valid, train<->golden, valid<->golden overlap by normalized INPUT text
     (and full-record text) must be zero.
  5. Reports label distribution (JSON output fields or short string labels) and length stats
     (chars + rough token estimate) to help pick cutoff_len.

Exit code 0 = all gates green. Non-zero = do NOT train.

Usage:
  python check_dataset.py --train train.jsonl [--valid valid.jsonl] [--golden golden.jsonl ...] \
      [--format alpaca|sharegpt] [--golden-text-field text] [--show N]
"""

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

WS = dict.fromkeys(map(ord, " \t\r\n　​‌‍﻿"))


def normalize(s: str) -> str:
    return unicodedata.normalize("NFKC", s).casefold().translate(WS)


def rough_tokens(s: str) -> int:
    # CJK chars ~1 token each in modern tokenizers; latin ~4 chars/token. Rough but
    # good enough to pick cutoff_len with margin.
    cjk = sum(1 for c in s if "一" <= c <= "鿿")
    other = len(s) - cjk
    return cjk + max(1, other // 4) if s else 0


def load_jsonl(path: Path):
    rows, errors = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                errors.append(f"{path.name}:{i}: JSON parse error: {e}")
    return rows, errors


def extract_alpaca(row):
    """Return (input_text, output_text, format_errors)."""
    errs = []
    out = row.get("output", "")
    if not isinstance(out, str) or not out.strip():
        errs.append("empty or non-string output")
    parts = [row.get("instruction", ""), row.get("input", "")]
    inp = "\n".join(p for p in parts if isinstance(p, str) and p)
    if not inp.strip():
        errs.append("empty instruction+input")
    for k in ("instruction", "input", "output", "system"):
        v = row.get(k)
        if v is not None and not isinstance(v, str):
            errs.append(f"field '{k}' is not a string")
    # leak keys: the combined prompt AND the bare payload — golden sets often store
    # the raw user text without the boilerplate instruction, and leakage must still
    # be caught. The payload is the `input` field when present (instruction is then
    # shared boilerplate and would false-positive on every row), else `instruction`.
    keys = {inp}
    payload = row.get("input") or row.get("instruction") or ""
    if isinstance(payload, str) and payload.strip():
        keys.add(payload)
    return inp, out if isinstance(out, str) else "", keys, errs


def extract_sharegpt(row):
    errs = []
    conv = row.get("conversations") or row.get("messages") or []
    if not isinstance(conv, list) or not conv:
        return "", "", ["missing/empty conversations"]
    user_tags = {"human", "observation", "user", "tool"}
    asst_tags = {"gpt", "function_call", "assistant"}
    inp_parts, out_parts = [], []
    for j, msg in enumerate(conv):
        tag = msg.get("from") or msg.get("role") or ""
        val = msg.get("value") or msg.get("content") or ""
        if not isinstance(val, str) or not val.strip():
            errs.append(f"turn {j}: empty/non-string value")
            continue
        if tag in user_tags:
            if j % 2 == 1:
                errs.append(f"turn {j}: user-side tag '{tag}' at assistant position")
            inp_parts.append(val)
        elif tag in asst_tags:
            if j % 2 == 0:
                errs.append(f"turn {j}: assistant tag '{tag}' at user position")
            out_parts.append(val)
        elif tag == "system":
            errs.append(f"turn {j}: system inside conversations; use top-level 'system' field")
        else:
            errs.append(f"turn {j}: unknown role tag '{tag}'")
    if not out_parts:
        errs.append("no assistant turn")
    keys = {"\n".join(inp_parts)} | set(inp_parts)
    return "\n".join(inp_parts), "\n".join(out_parts), keys, errs


def label_of(output: str):
    """Best-effort label extraction for distribution reporting."""
    s = output.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            items = []
            for k, v in obj.items():
                if isinstance(v, (str, int, bool)):
                    items.append(f"{k}={v}")
                elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                    items.append(f"{k}=[{','.join(sorted(v)) or '-'}]")
            return items
    except (json.JSONDecodeError, ValueError):
        pass
    return [s] if len(s) <= 64 else None


def pct(xs, p):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--valid", type=Path)
    ap.add_argument("--golden", type=Path, nargs="*", default=[])
    ap.add_argument("--format", choices=["alpaca", "sharegpt"], default="alpaca")
    ap.add_argument("--golden-text-field", default=None,
                    help="If golden is not in LLaMA-Factory format, name of its raw text field (e.g. 'text').")
    ap.add_argument("--show", type=int, default=5, help="Max examples to print per problem class.")
    args = ap.parse_args()

    extract = extract_alpaca if args.format == "alpaca" else extract_sharegpt
    failures = []

    def report(title, items):
        if items:
            failures.append(title)
            print(f"\n[FAIL] {title} ({len(items)})")
            for it in items[: args.show]:
                print(f"   - {it}")
            if len(items) > args.show:
                print(f"   ... and {len(items) - args.show} more")
        else:
            print(f"[ OK ] {title}: 0")

    def load_split(path, is_golden=False):
        rows, parse_errors = load_jsonl(path)
        recs, fmt_errors = [], []
        for lineno, row in rows:
            if is_golden and args.golden_text_field:
                txt = row.get(args.golden_text_field, "")
                if isinstance(txt, str) and txt.strip():
                    recs.append({"line": lineno, "inp": txt, "out": "",
                                 "keys": {txt}, "row": row})
                else:
                    fmt_errors.append(f"{path.name}:{lineno}: empty '{args.golden_text_field}'")
                continue
            inp, out, keys, errs = extract(row)
            for e in errs:
                fmt_errors.append(f"{path.name}:{lineno}: {e}")
            recs.append({"line": lineno, "inp": inp, "out": out, "keys": keys, "row": row})
        return recs, parse_errors, fmt_errors

    print(f"=== Dataset gate ({args.format}) ===")
    train, tp_err, tf_err = load_split(args.train)
    print(f"\ntrain: {args.train} ({len(train)} rows)")
    report("train JSON parse errors", tp_err)
    report("train format errors", tf_err)

    # internal dedup (normalized full input+output)
    seen, dups = {}, []
    for r in train:
        key = normalize(r["inp"] + "\x00" + r["out"])
        if key in seen:
            dups.append(f"line {r['line']} duplicates line {seen[key]}")
        else:
            seen[key] = r["line"]
    report("train internal exact duplicates (normalized)", dups)

    # input-only duplicate check (same input, different label = label conflict)
    by_inp = {}
    conflicts = []
    for r in train:
        k = normalize(r["inp"])
        if k in by_inp and normalize(by_inp[k]["out"]) != normalize(r["out"]):
            conflicts.append(
                f"line {r['line']} same input as line {by_inp[k]['line']} but different output")
        by_inp.setdefault(k, r)
    report("train label conflicts (same input, different output)", conflicts)

    splits = {"train": train}
    if args.valid:
        valid, vp_err, vf_err = load_split(args.valid)
        print(f"\nvalid: {args.valid} ({len(valid)} rows)")
        report("valid JSON parse errors", vp_err)
        report("valid format errors", vf_err)
        splits["valid"] = valid

    for gpath in args.golden:
        golden, gp_err, gf_err = load_split(gpath, is_golden=True)
        name = f"golden:{gpath.name}"
        print(f"\n{name} ({len(golden)} rows)")
        report(f"{name} parse errors", gp_err)
        if not args.golden_text_field:
            report(f"{name} format errors", gf_err)
        splits[name] = golden

    # cross-split leakage: any normalized leak key shared between splits.
    # Keys per record = combined prompt + each bare payload piece, so a golden set
    # storing raw user text still matches train rows that wrap it in an instruction.
    def norm_keys(r):
        return {normalize(k) for k in r["keys"] if k and k.strip()}

    names = list(splits)
    print()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            b_index = {}
            for r in splits[b]:
                for k in norm_keys(r):
                    b_index.setdefault(k, r["line"])
            hits = []
            for r in splits[a]:
                match = next((k for k in norm_keys(r) if k in b_index), None)
                if match is not None:
                    hits.append(f"{a} line {r['line']} == {b} line {b_index[match]}")
            report(f"leakage {a} ∩ {b} (normalized text)", hits)

    # label distribution + length stats for train
    print("\n=== train label distribution ===")
    counter = Counter()
    unlabelable = 0
    for r in train:
        labels = label_of(r["out"])
        if labels is None:
            unlabelable += 1
        else:
            counter.update(labels)
    for k, v in counter.most_common(40):
        print(f"  {v:>7}  {k}")
    if unlabelable:
        print(f"  ({unlabelable} rows with long free-text output — length stats only)")

    print("\n=== train length stats (rough tokens, for cutoff_len) ===")
    for part, key in (("input", "inp"), ("output", "out"), ("input+output", None)):
        toks = [rough_tokens(r["inp"]) + rough_tokens(r["out"]) if key is None
                else rough_tokens(r[key]) for r in train]
        print(f"  {part:<13} p50={pct(toks, .5):>6}  p95={pct(toks, .95):>6}  "
              f"p99={pct(toks, .99):>6}  max={max(toks) if toks else 0:>6}")
    sys_toks = [rough_tokens(r["row"].get("system", "") or "") for r in train]
    if any(sys_toks):
        print(f"  {'system':<13} p50={pct(sys_toks, .5):>6}  max={max(sys_toks):>6}"
              f"   (add to cutoff_len budget)")
    print("  → set cutoff_len ≥ p99(input+output+system) with margin; template tokens add ~20-50.")

    print()
    if failures:
        print(f"GATE FAILED: {len(failures)} check(s) red — do NOT train on this data.")
        for f in failures:
            print(f"  ✗ {f}")
        sys.exit(1)
    print("GATE PASSED: all checks green.")


if __name__ == "__main__":
    main()
