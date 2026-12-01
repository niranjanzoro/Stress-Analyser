"""Compatibility wrapper for archive rollback.

Usage:
  python -m src.rollback <target> <version>
"""

import sys

from .promote import rollback_model


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m src.rollback <target> <version>", file=sys.stderr)
        return 2
    target, version = argv
    try:
        import json
        print(json.dumps(rollback_model(target, version), indent=2))
    except Exception as exc:
        print(f"[rollback] Refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
