"""Add quintic zero-to-first-target and/or last-target-to-zero transitions."""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--approach-duration", type=float, default=0.0,
                        help="Optional seconds from zero to the first target; 0 preserves original start")
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.duration, args.fps)):
        parser.error("duration and fps must be finite and positive")
    if not math.isfinite(args.approach_duration) or args.approach_duration < 0:
        parser.error("approach-duration must be finite and non-negative")
    suffix = "_smooth_start_return_zero.csv" if args.approach_duration else "_return_zero.csv"
    output = args.output or args.source.with_name(args.source.stem + suffix)
    if output.resolve() == args.source.resolve():
        parser.error("Output must differ from source; original CSV is preserved")
    with args.source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        expected = ["elapsed_s", *[f"joint{i}_command_deg" for i in range(1, 7)]]
        if fields != expected:
            parser.error(f"Expected CSV columns: {expected}")
        rows = list(reader)
    if not rows:
        parser.error("Source CSV is empty")
    numbers = [[float(row[key]) for key in fields] for row in rows]
    if not all(math.isfinite(x) for row in numbers for x in row):
        parser.error("Non-finite CSV value")
    if numbers[0][0] < 0 or any(b[0] <= a[0] for a, b in zip(numbers, numbers[1:])):
        parser.error("elapsed_s must be non-negative and strictly increasing")
    approach_count = math.ceil(args.approach_duration * args.fps)
    approach_duration = approach_count / args.fps
    # Preserve source intervals; shift its first row to the approach endpoint.
    time_shift = approach_duration - numbers[0][0] if approach_count else 0.0
    start_time = numbers[-1][0] + time_shift
    start_angles = numbers[-1][1:]
    count = math.ceil(args.duration * args.fps)
    duration = count / args.fps
    # Analytic peak rates for q(t)=q0*(1-10u^3+15u^4-6u^5).
    excursion = max(abs(x) for x in start_angles)
    if approach_count:
        print(f"Approach: {approach_count} new samples, {approach_duration:.3f}s, "
              f"peak target speed {1.875 * max(abs(x) for x in numbers[0][1:]) / approach_duration:.3f} deg/s")
    print(f"Return: {count} samples, {duration:.3f}s, {args.fps:g} Hz")
    print(f"Return-segment peak target speed: {1.875 * excursion / duration:.3f} deg/s; "
          f"peak target acceleration: {10 / math.sqrt(3) * excursion / duration**2:.3f} deg/s^2")
    # Exclusive create prevents accidental overwriting of an existing output.
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for step in range(approach_count):
            u = step / approach_count
            blend = 10 * u**3 - 15 * u**4 + 6 * u**5
            writer.writerow(dict(zip(fields, [f"{step / args.fps:.9f}",
                *[f"{blend * angle:.9f}" for angle in numbers[0][1:]]])))
        for row in rows:
            if approach_count:
                row = {**row, "elapsed_s": f"{float(row['elapsed_s']) + time_shift:.9f}"}
            writer.writerow(row)
        for step in range(1, count + 1):
            u = step / count
            blend = 10 * u**3 - 15 * u**4 + 6 * u**5
            values = [(1 - blend) * angle for angle in start_angles]
            writer.writerow(dict(zip(fields, [f"{start_time + step / args.fps:.9f}",
                                               *[f"{value:.9f}" for value in values]])))
    print(f"Saved: {output.resolve()}")
    print("Only boundary target segments are smoothed. Original internal jumps remain. "
          "Junction velocities, actual tracking, limits and collisions are NOT certified.")


if __name__ == "__main__":
    main()
