# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20, winner-takes-all). `main.py` reads one irregularly sampled
vibration series per `.in` file and writes the label plus onset time per
`.out` file.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

Python 3.13, standard library only. No network, no randomness, no wall
clock: the same input always produces the same output bytes. Runs in well
under the 1.2 s per-case cap (about 0.01 s on the public examples, 0.6 s on
a 30,000-reading series).

## Method

1. **Separate active from inactive.** Inactive periods log low floor
   readings. The split is the largest log-space gap below the overall
   median, accepted only when the lower group's median is tiny in absolute
   terms (or relative to the upper group). Isolated sensor glitches (more
   than 3x, or less than 1/3, of the neighbouring active median) are
   dropped for shape analysis but still count as active timestamps.
2. **Insufficient data.** Fewer than 15 active readings, or an active span
   under 14 days, wins over any shape. A clear upward departure only at
   the very end, with 2–5 elevated readings and under 7 days from the
   pre-departure midpoint to the last reading, is also insufficient data
   (unless an earlier change is already confirmed, or the tail is a
   restart transient, a return to an earlier high regime, or a lone glitch).
3. **Spike first.** A multi-reading, multi-day elevation that recovers
   toward the earlier baseline. The main scan works on a 7-reading median
   (elevation ≥1.5x a low-quartile pre level, a pre window that does not
   trend upward, recovery to at most 55% of the peak height, and a settled
   end). A stricter fallback scan on a 3-reading median catches short
   spikes a wide median would hide (flat-topped, at most 12 days, back to
   the operating band).
4. **Step vs rise.** A two-level step fit and a flat-plus-linear rise fit
   are compared on the log-smoothed series. A step needs a significant
   level shift (Welch t > 4 at ≥1.15x, or ≥1.35x outright), confirmation at
   a 15-reading scale, and must not be a recurring operating level (the
   post level seen before the step, or the pre level seen after it). A
   rise needs the rise model to beat the step model by a clear margin per
   reading and its end level far above its pre level.
5. **Onsets.** Steps use the midpoint of the readings bracketing the fitted
   split. Rises use the median of the log-space kink, the linear-space
   kink, and the threshold crossing when it falls between them. Spikes use
   the midpoint bracketing the first elevated reading (backtracked along
   the leading edge for the fallback scan).

## Results on the public examples

8/8 with the kit's checker (labels and onsets all within tolerance):
dev-1 sustained_rise, dev-2 no_change, dev-3 insufficient_data,
dev-4 step_stable, dev-5 no_change, dev-6 step_stable,
dev-7 spike_recovery, dev-8 no_change.

A synthetic generator mimicking the public examples (operating levels,
floor blocks, glitches, restart transients; 12 rises, 8 steps, 8 spikes,
8 no-change) scores 35/36. The one miss is a rise that saturates so fast
it is nearly a step, and one small step with strong post-step level drift
gets the right label but an onset 35 days late.

## License

MIT. See `LICENSE`.
