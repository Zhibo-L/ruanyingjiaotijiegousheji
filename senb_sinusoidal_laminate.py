import argparse
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np
import matplotlib.pyplot as plt


@dataclass
class Params:
    L: float
    H: float
    B: float
    a0: float
    notch_pos: str
    t: float
    n_layers: int
    phase_mode: str
    dphi: float
    phi0: float
    r: float
    lambda_: float
    n_cycles: float
    soft_color: str
    hard_color: str
    alpha: float
    strict_mode: bool
    draw_interfaces_in_notch: bool
    n_points: int
    save: str
    dphi_unit: str


def parse_angle(value: str, default_unit: str) -> float:
    text = value.strip().lower()
    if text.endswith("deg"):
        number = float(text[:-3])
        return math.radians(number)
    if text.endswith("rad"):
        number = float(text[:-3])
        return number
    number = float(text)
    if default_unit == "deg":
        return math.radians(number)
    return number


def parse_args() -> Params:
    parser = argparse.ArgumentParser(
        description="Visualize sinusoidal laminate SENB specimen cross-section."
    )
    parser.add_argument("--L", type=float, default=80.0, help="Total length L (mm).")
    parser.add_argument("--H", type=float, default=16.0, help="Total height H (mm).")
    parser.add_argument("--B", type=float, default=8.0, help="Width B (mm), for annotation.")
    parser.add_argument("--a0", type=float, default=8.0, help="Notch/crack length a0 (mm).")
    parser.add_argument(
        "--notch_pos",
        type=str,
        default="mid",
        choices=["mid", "bottom"],
        help="Notch position: mid or bottom.",
    )
    parser.add_argument("--t", type=float, default=1.0, help="Layer thickness t (mm).")
    parser.add_argument(
        "--n_layers",
        type=int,
        default=0,
        help="Number of layers (override t); 0 means auto.",
    )
    parser.add_argument(
        "--phase_mode",
        type=str,
        default="linear",
        choices=["same", "alternate", "linear"],
        help="Phase mode: same, alternate, linear.",
    )
    parser.add_argument(
        "--dphi",
        type=str,
        default=str(math.pi / 2),
        help="Phase difference between layers, supports suffix deg/rad.",
    )
    parser.add_argument(
        "--dphi_unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit for dphi if no suffix is provided.",
    )
    parser.add_argument(
        "--phi0",
        type=str,
        default="0",
        help="Initial phase for layer 0, supports suffix deg/rad.",
    )
    parser.add_argument("--r", type=float, default=0.2, help="Undulation ratio r=2A/λ.")
    parser.add_argument(
        "--lambda_",
        type=float,
        default=0.0,
        help="Wavelength λ (mm). If 0, use N_cycles.",
    )
    parser.add_argument(
        "--N_cycles",
        type=float,
        default=4.0,
        help="Number of sinusoidal cycles across length.",
    )
    parser.add_argument(
        "--soft_color",
        type=str,
        default="#8ecae6",
        help="Color for soft layers.",
    )
    parser.add_argument(
        "--hard_color",
        type=str,
        default="#ffb703",
        help="Color for hard layers.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.4,
        help="Alpha for layer fills.",
    )
    parser.add_argument(
        "--strict_mode",
        action="store_true",
        help="If set, raise error when A causes boundary to exceed [0,H].",
    )
    parser.add_argument(
        "--draw_interfaces_in_notch",
        action="store_true",
        help="If set, draw interfaces in notch region with dashed style.",
    )
    parser.add_argument(
        "--n_points",
        type=int,
        default=2000,
        help="Number of x samples.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="none",
        choices=["none", "png", "svg", "both"],
        help="Save figure as png/svg/both or none.",
    )

    args = parser.parse_args()

    dphi = parse_angle(args.dphi, args.dphi_unit)
    phi0 = parse_angle(args.phi0, args.dphi_unit)

    lambda_ = args.lambda_
    n_cycles = args.N_cycles
    if lambda_ <= 0:
        if n_cycles <= 0:
            raise ValueError("Either lambda_ > 0 or N_cycles > 0 is required.")
        lambda_ = args.L / n_cycles
    else:
        n_cycles = args.L / lambda_

    if args.n_layers and args.n_layers > 0:
        n_layers = args.n_layers
        t = args.H / n_layers
        print(f"n_layers specified. Updating t = H/n_layers = {t:.4f} mm")
    else:
        t = args.t
        n_layers = int(math.floor(args.H / t))

    return Params(
        L=args.L,
        H=args.H,
        B=args.B,
        a0=args.a0,
        notch_pos=args.notch_pos,
        t=t,
        n_layers=n_layers,
        phase_mode=args.phase_mode,
        dphi=dphi,
        phi0=phi0,
        r=args.r,
        lambda_=lambda_,
        n_cycles=n_cycles,
        soft_color=args.soft_color,
        hard_color=args.hard_color,
        alpha=args.alpha,
        strict_mode=args.strict_mode,
        draw_interfaces_in_notch=args.draw_interfaces_in_notch,
        n_points=args.n_points,
        save=args.save,
        dphi_unit=args.dphi_unit,
    )


def validate_params(params: Params) -> None:
    if params.L <= 0 or params.H <= 0 or params.B <= 0:
        raise ValueError("L, H, B must be positive.")
    if params.t <= 0:
        raise ValueError("t must be positive.")
    if params.a0 <= 0 or params.a0 >= params.L:
        raise ValueError("a0 must be in (0, L).")
    if params.r <= 0:
        raise ValueError("r must be positive.")
    if params.lambda_ <= 0:
        raise ValueError("lambda_ must be positive.")
    if params.n_layers <= 0:
        raise ValueError("n_layers must be positive.")


def compute_amplitude(params: Params) -> float:
    return params.r * params.lambda_ / 2.0


def phase_for_layer(k: int, params: Params) -> float:
    if params.phase_mode == "same":
        return params.phi0
    if params.phase_mode == "alternate":
        return params.phi0 + k * math.pi
    return params.phi0 + k * params.dphi


def enforce_amplitude_bounds(A: float, params: Params) -> float:
    if params.n_layers <= 1:
        return 0.0
    y0_values = [k * params.t for k in range(1, params.n_layers)]
    max_allowed = min(min(y0, params.H - y0) for y0 in y0_values)
    if A <= max_allowed:
        return A
    if params.strict_mode:
        raise ValueError(
            f"Amplitude A={A:.4f} exceeds bounds; max allowed is {max_allowed:.4f}."
        )
    scaled = max_allowed
    print(
        f"Amplitude A too large; scaling from {A:.4f} to {scaled:.4f} to fit [0,H]."
    )
    return scaled


def build_boundaries(x: np.ndarray, params: Params, A: float) -> list[np.ndarray]:
    k_values = range(0, params.n_layers + 1)
    boundaries = []
    for k in k_values:
        if k == 0:
            y = np.zeros_like(x)
        elif k == params.n_layers:
            y = np.full_like(x, params.H)
        else:
            y0 = k * params.t
            phi = phase_for_layer(k, params)
            y = y0 + A * np.sin(2 * math.pi * x / params.lambda_ + phi)
            y = np.clip(y, 0.0, params.H)
        boundaries.append(y)
    return boundaries


def plot_laminate(
    x: np.ndarray, boundaries: list[np.ndarray], params: Params, A: float
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))

    for i in range(params.n_layers):
        y_low = boundaries[i]
        y_high = boundaries[i + 1]
        y_min = np.minimum(y_low, y_high)
        y_max = np.maximum(y_low, y_high)
        color = params.soft_color if i % 2 == 0 else params.hard_color
        label = "Soft layer" if i == 0 else ("Hard layer" if i == 1 else None)
        ax.fill_between(x, y_min, y_max, color=color, alpha=params.alpha, label=label)

    for k, y in enumerate(boundaries):
        if params.draw_interfaces_in_notch:
            notch_mask = x <= params.a0
            ax.plot(x[~notch_mask], y[~notch_mask], color="black", linewidth=1.0)
            ax.plot(
                x[notch_mask],
                y[notch_mask],
                color="black",
                linewidth=1.0,
                linestyle="--",
                label="Interfaces" if k == 1 else None,
            )
        else:
            notch_mask = x > params.a0
            ax.plot(
                x[notch_mask],
                y[notch_mask],
                color="black",
                linewidth=1.0,
                label="Interfaces" if k == 1 else None,
            )

    ax.plot([0, params.L, params.L, 0, 0], [0, 0, params.H, params.H, 0], color="black")

    notch_y = params.H / 2 if params.notch_pos == "mid" else 0.0
    ax.plot(
        [0, params.a0],
        [notch_y, notch_y],
        color="red",
        linewidth=3.0,
        label="Notch/Crack",
    )
    ax.annotate(
        "a0",
        xy=(params.a0, notch_y),
        xytext=(params.a0 + 0.02 * params.L, notch_y + 0.05 * params.H),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red",
    )

    ax.set_title("SENB sinusoidal laminate")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_xlim(0, params.L)
    ax.set_ylim(0, params.H)
    ax.axis("equal")
    ax.grid(True, linestyle="--", alpha=0.4)

    param_text = (
        f"L={params.L} mm\nH={params.H} mm\nB={params.B} mm\n"
        f"a0={params.a0} mm\nt={params.t:.3f} mm\n"
        f"n_layers={params.n_layers}\nphase_mode={params.phase_mode}\n"
        f"dphi={params.dphi:.3f} rad\nA={A:.3f} mm\n"
        f"lambda={params.lambda_:.3f} mm\nr={params.r}\n"
        f"N_cycles={params.n_cycles:.2f}"
    )
    ax.text(
        1.02,
        0.98,
        param_text,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.legend(loc="lower right")

    if params.save != "none":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"senb_sinusoidal_{timestamp}"
        if params.save in ("png", "both"):
            fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        if params.save in ("svg", "both"):
            fig.savefig(f"{base}.svg", bbox_inches="tight")

    plt.show()


def main() -> None:
    params = parse_args()
    validate_params(params)
    A = compute_amplitude(params)
    A = enforce_amplitude_bounds(A, params)
    x = np.linspace(0, params.L, params.n_points)
    boundaries = build_boundaries(x, params, A)
    plot_laminate(x, boundaries, params, A)


if __name__ == "__main__":
    main()
