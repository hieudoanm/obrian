"""Launch OBrian Desktop: ``python -m obrian_desktop`` or ``obrian-desktop``."""

import sys


def main() -> int:
    from obrian_desktop.app import run

    return run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
