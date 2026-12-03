import sys

USAGE = """Usage:  hyperdrone COMMAND [OPTIONS]

The fastest drone simulator: L2F multirotor dynamics and RL environments on the HyperLux raytracer.

Commands:
  benchmark   Measure HyperLux rendering throughput (simulator-matrix configuration)

Run 'hyperdrone COMMAND --help' for more information on a command."""


def main(arguments=None):
    arguments = sys.argv[1:] if arguments is None else arguments
    command, options = (arguments[0], arguments[1:]) if arguments else ("", [])
    if command == "benchmark":
        from hyperlux.examples import benchmark
        return benchmark.main(options, prog="hyperdrone benchmark")
    if command in ("-h", "--help"):
        print(USAGE)
        return 0
    print(USAGE, file=sys.stderr)
    if command:
        print(f"\nhyperdrone: '{command}' is not a hyperdrone command.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
