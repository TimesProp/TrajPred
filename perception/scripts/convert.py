"""Convert an original dataset into the unified uds-v1 index (images are not copied).

    python scripts/convert.py --dataset fzi-aura --src ../data/fzi-aura --out ../data/unified/fzi-aura
    python scripts/convert.py --dataset griffin  --src ../data/griffin  --out ../data/unified/griffin
    (add --max-sequences 3 for a quick try)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.convert import CONVERTERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CONVERTERS))
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sequences", type=int)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t = time.time()
    n = CONVERTERS[a.dataset](a.src, a.out, max_sequences=a.max_sequences, workers=a.workers)
    print(f"{a.dataset}: {n} sequences -> {a.out} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
