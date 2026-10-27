"""Entry point of the Debian package: /usr/lib/reconframe holds the reconframe package next to this file."""
import sys

if __name__ == "__main__":
    command = sys.argv.pop(1) if len(sys.argv) > 1 else "cli"
    if command == "desktop":
        sys.argv[0] = "reconframe-desktop"
        from reconframe.desktop import main
    else:
        sys.argv[0] = "reconframe"
        from reconframe.cli import main
    sys.exit(main())
