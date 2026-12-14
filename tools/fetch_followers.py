#!/usr/bin/env python3
"""Build data/followers.csv — follower counts of Twitter accounts.

Source: SNAP Higgs Twitter Dataset, file higgs-social_network.edgelist.gz
(https://snap.stanford.edu/data/higgs-twitter.html; M. De Domenico, A. Lima,
P. Mougel, M. Musolesi, "The Anatomy of a Scientific Rumor", Scientific
Reports 3, 2980, 2013). It is the anonymized follow graph among the 456,626
accounts that posted about the Higgs boson discovery in July 2012, so a
follower count here counts only followers inside that set.

Each line "A B" is one follow. The dataset page does not say which way it
points; the counts settle it: the most frequent B appears ~51,000 times while
no A appears more than ~1,300 times, so A follows B and the number of lines
with B in the second column is B's follower count. The check below stops the
tool if a new version of the file breaks that.

Output CSV columns: followers,accounts — how many accounts have exactly that
many followers (accounts with no follower are left out).
Author-side tool — the deck reads the committed data/followers.csv.
"""

import csv
import gzip
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

URL = "https://snap.stanford.edu/data/higgs-social_network.edgelist.gz"
OUT = Path(__file__).resolve().parent.parent / "data" / "followers.csv"


def count(path):
    followers, following = Counter(), Counter()
    with gzip.open(path, "rt") as f:
        for line in f:
            a, b = line.split()
            following[a] += 1
            followers[b] += 1
    return followers, following


def main():
    if len(sys.argv) > 1:              # already-downloaded edge list
        followers, following = count(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "edgelist.gz"
            urllib.request.urlretrieve(URL, path)
            followers, following = count(path)

    edges = sum(followers.values())
    if edges != 14_855_842:
        raise ValueError(f"unexpected edge count: {edges}")
    if max(followers.values()) < 10 * max(following.values()):
        raise ValueError("second column no longer looks like the followed account")

    table = sorted(Counter(followers.values()).items(), reverse=True)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["followers", "accounts"])
        w.writerows(table)
    print(f"{len(followers)} accounts with a follower, {len(table)} rows -> {OUT}")


if __name__ == "__main__":
    main()
