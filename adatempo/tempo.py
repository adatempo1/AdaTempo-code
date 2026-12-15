"""Shared AdaTempo consensus and paper speed schedule."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def add_protocol_arg(parser):
    parser.add_argument("--protocol", choices=("compatible", "paper"), default="compatible",
                        help="Preserve existing schedules or apply the equations in Sec. III")


def consensus_mad(profiles, scale, *, legacy_sigma=None):
    profiles = np.asarray(profiles, dtype=np.float64)
    if profiles.ndim != 2 or profiles.shape[0] < 2 or not np.isfinite(profiles).all() or scale <= 0:
        raise ValueError("Need finite aligned profiles from at least two demonstrations")
    median = np.median(profiles, axis=0)
    if legacy_sigma is not None:
        median = gaussian_filter1d(median, sigma=legacy_sigma, mode="nearest")
    mad = np.median(np.abs(profiles - median), axis=0)
    return median, 1.0 / (1.0 + (mad / scale) ** 2)


def consensus_for_run(profiles, centers, args):
    sigma = args.tempo_smooth_bins if args.consensus_mode == "legacy" else None
    median, confidence = consensus_mad(profiles, args.confidence_mad_scale, legacy_sigma=sigma)
    if args.protocol == "compatible":
        mask = (centers < args.boundary_phase) | (centers > 1.0 - args.boundary_phase)
        median[mask] = confidence[mask] = 0
    return median, confidence


def interpolate_profile(phase, centers, values, args):
    if args.protocol == "paper":
        return np.interp(phase, centers, values)
    return np.interp(phase, centers, values, left=0.0, right=0.0)


def plan(gate, args):
    if not (1 <= args.c_base <= args.c_free and args.softmin_temperature > 0 and args.lookahead >= 1):
        raise ValueError("Invalid acceleration bounds, temperature or window")
    prior = args.c_base + (args.c_free - args.c_base) * np.asarray(gate, dtype=np.float64)
    # Clamp the prior at both ends of the source timeline before lookahead.
    t = np.linspace(0, 1, len(prior))
    prior[(t < args.boundary_phase) | (t > 1 - args.boundary_phase)] = args.c_base
    samples = np.lib.stride_tricks.sliding_window_view(
        np.pad(prior, (0, args.lookahead - 1), mode="edge"), args.lookahead)
    low = samples.min(axis=1)
    beta = args.softmin_temperature
    future = low - beta * np.log(np.exp((low[:, None] - samples) / beta).mean(axis=1))
    speed = np.empty_like(future)
    speed[0] = args.c_base
    for i in range(1, len(speed)):
        speed[i] = speed[i-1] + np.clip(future[i] - speed[i-1], -args.slew_down, args.slew_up)
    return prior, future, speed
