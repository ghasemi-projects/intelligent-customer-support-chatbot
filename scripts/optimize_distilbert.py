"""Export FP32 or dynamically quantize the verified graph for CPU inference."""

import argparse
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import torch
    from threadpoolctl import threadpool_limits

    from customer_support import optimization as opt

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Compare dynamic INT8 with both FP32 runtimes",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Reuse the checked graph"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        rows = opt.inputs()
        if args.int8:
            if not args.verify_only:
                opt.quantize()
            opt.validate_int8(rows)
            opt.controlled_benchmark(rows)
            return
        if not args.verify_only:
            opt.export(rows)
        opt.benchmark(rows)


if __name__ == "__main__":
    main()
