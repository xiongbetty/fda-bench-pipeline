#!/usr/bin/env python3
import random

def make_section_pairs(full_rows, targeted, num_random=6, seed=13):
    """
    full_rows: list of dicts from full.jsonl
    targeted : list of (section_title_exact, section_title_exact)
               (use titles exactly as they appear in full.jsonl)
    """
    rnd = random.Random(seed)
    titles = {}
    for r in full_rows:
        t = (r.get("section_title","") or "").strip()
        titles.setdefault(t, []).append(r)

    out = []
    for s1, s2 in targeted:
        if s1 in titles and s2 in titles:
            out.append((s1, s2))

    keys = list(titles.keys())
    seen = set(tuple(sorted(x)) for x in out)
    tries = 0
    while len(out) < len(targeted) + num_random and tries < 200:
        a, b = rnd.sample(keys, 2)
        key = tuple(sorted((a, b)))
        if a != b and key not in seen:
            out.append((a, b)); seen.add(key)
        tries += 1
    return out
