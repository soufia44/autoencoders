"""Phase 3: End-to-end transmitter...mobile channel...receiver chain with autoencoders.

This script implements the Phase 3 system described in the report:
- Transmitter: encoder neural network mapping one-hot messages to n real channel uses (I/Q)
- Mobile channel: optional path loss + optional Rayleigh fading + AWGN
- Receiver: decoder neural network producing symbol probabilities

It trains the chain end-to-end and evaluates BER vs SNR.

Usage (example):
    python run_phase3_chain.py --epochs 20 --snr-train 7 --channel rayleigh --path-loss \
        --distance 200 --outdir report --no-gpu
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils_communication import calculate_ber_from_symbols, normalize_power


@dataclass
class PathLossConfig:
    d0_m: float = 1.0
    pl_d0_db: float = 30.0
    n: float = 3.5
    shadow_std_db: float = 0.0


def path_loss_db(
    distance_m: torch.Tensor,
    cfg: PathLossConfig,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Log-distance path loss in dB with optional log-normal shadowing."""
    # Guard against invalid distances
    distance_m = torch.clamp(distance_m, min=cfg.d0_m)

    pl_db = cfg.pl_d0_db + 10.0 * cfg.n * torch.log10(distance_m / cfg.d0_m)

    if cfg.shadow_std_db > 0:
        if rng is None:
            shadow = torch.randn_like(pl_db) * cfg.shadow_std_db
        else:
            shadow = torch.randn(pl_db.shape, generator=rng, device=pl_db.device) * cfg.shadow_std_db
        pl_db = pl_db + shadow

    return pl_db


def path_loss_amplitude(
    distance_m: torch.Tensor,
    cfg: PathLossConfig,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Amplitude scaling factor alpha(d) = 10^{-PL(d)/20}."""
    pl_db = path_loss_db(distance_m, cfg=cfg, rng=rng)
    return torch.pow(10.0, -pl_db / 20.0)


def rayleigh_fading_amplitude(
    batch_size: int,
    device: torch.device,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Flat Rayleigh fading amplitude (scalar per sample)."""
    if rng is None:
        h_real = torch.randn((batch_size,), device=device) / math.sqrt(2.0)
        h_imag = torch.randn((batch_size,), device=device) / math.sqrt(2.0)
    else:
        h_real = torch.randn((batch_size,), generator=rng, device=device) / math.sqrt(2.0)
        h_imag = torch.randn((batch_size,), generator=rng, device=device) / math.sqrt(2.0)
    h = torch.sqrt(h_real**2 + h_imag**2)
    return h


def rayleigh_fading_complex(
    batch_size: int,
    device: torch.device,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat Rayleigh fading as a complex coefficient h = h_r + j h_i (per sample)."""
    if rng is None:
        h_real = torch.randn((batch_size,), device=device) / math.sqrt(2.0)
        h_imag = torch.randn((batch_size,), device=device) / math.sqrt(2.0)
    else:
        h_real = torch.randn((batch_size,), generator=rng, device=device) / math.sqrt(2.0)
        h_imag = torch.randn((batch_size,), generator=rng, device=device) / math.sqrt(2.0)
    return h_real, h_imag


def apply_phase_rotation_iq(
    x: torch.Tensor,
    cos_phi: torch.Tensor,
    sin_phi: torch.Tensor,
) -> torch.Tensor:
    """Apply complex phase rotation to an (I,Q) real vector.

    x shape: (batch, n_channel) where (I,Q) pairs represent complex symbols.
    cos_phi, sin_phi shape: (n_pairs,) or (1, n_pairs)
    """
    batch_size, n_channel = x.shape
    n_pairs = n_channel // 2
    if n_pairs == 0:
        return x

    i = x[:, 0 : 2 * n_pairs : 2]
    q = x[:, 1 : 2 * n_pairs : 2]

    # Broadcast to (batch, n_pairs)
    cos_phi = cos_phi.view(1, -1).to(x.device)
    sin_phi = sin_phi.view(1, -1).to(x.device)

    i_rot = i * cos_phi - q * sin_phi
    q_rot = i * sin_phi + q * cos_phi

    out = x.clone()
    out[:, 0 : 2 * n_pairs : 2] = i_rot
    out[:, 1 : 2 * n_pairs : 2] = q_rot
    return out


def add_awgn_with_reference_power(
    clean_signal: torch.Tensor,
    reference_signal: torch.Tensor,
    snr_db: float,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Add AWGN such that SNR is defined w.r.t. reference_signal power.

    This is important for the path-loss effect: if we set the noise based on the
    *received* power, then path loss would not change the effective SNR.

    Here, noise power is computed from the reference signal (typically the
    normalized transmitted signal before path loss / fading).
    """
    snr_linear = 10.0 ** (snr_db / 10.0)
    ref_power = torch.mean(reference_signal**2)
    noise_power = ref_power / snr_linear
    noise_std = torch.sqrt(noise_power)

    if rng is None:
        noise = torch.randn_like(clean_signal) * noise_std
    else:
        noise = torch.randn(clean_signal.shape, generator=rng, device=clean_signal.device) * noise_std

    return clean_signal + noise


def mobile_channel(
    x: torch.Tensor,
    snr_db: float,
    channel: str,
    use_path_loss: bool,
    distance_m: torch.Tensor,
    pl_cfg: PathLossConfig,
    doppler_hz: float = 0.0,
    symbol_period_s: float = 1e-3,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mobile channel layer: path loss + fading + Doppler (phase) + AWGN."""
    batch_size, n_channel = x.shape

    # Large-scale attenuation
    if use_path_loss:
        alpha = path_loss_amplitude(distance_m, cfg=pl_cfg, rng=rng).to(x.device)
    else:
        alpha = torch.ones((batch_size,), device=x.device)

    # Small-scale fading
    if channel == "rayleigh":
        h_real, h_imag = rayleigh_fading_complex(batch_size=batch_size, device=x.device, rng=rng)
    elif channel == "awgn":
        h_real = torch.ones((batch_size,), device=x.device)
        h_imag = torch.zeros((batch_size,), device=x.device)
    else:
        raise ValueError(f"Unknown channel '{channel}'. Use 'awgn' or 'rayleigh'.")

    # Apply complex flat fading on each (I,Q) pair, and alpha scaling.
    n_pairs = n_channel // 2
    if n_pairs > 0:
        i = x[:, 0 : 2 * n_pairs : 2]
        q = x[:, 1 : 2 * n_pairs : 2]

        # (h_r + j h_i) * (i + j q)
        i_f = i * h_real.unsqueeze(1) - q * h_imag.unsqueeze(1)
        q_f = i * h_imag.unsqueeze(1) + q * h_real.unsqueeze(1)

        clean = x.clone()
        clean[:, 0 : 2 * n_pairs : 2] = i_f
        clean[:, 1 : 2 * n_pairs : 2] = q_f
    else:
        clean = x

    clean = clean * alpha.unsqueeze(1)

    # Doppler: model as a phase rotation across channel uses (pairs).
    # For simplicity, we assume the symbol index corresponds to time t = k*T_s.
    if doppler_hz != 0.0 and n_pairs > 0:
        pair_idx = torch.arange(n_pairs, device=x.device, dtype=torch.float32)
        phi = 2.0 * math.pi * float(doppler_hz) * float(symbol_period_s) * pair_idx
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        clean = apply_phase_rotation_iq(clean, cos_phi=cos_phi, sin_phi=sin_phi)
    else:
        cos_phi = torch.ones((max(n_pairs, 1),), device=x.device)
        sin_phi = torch.zeros((max(n_pairs, 1),), device=x.device)

    # Add noise based on *transmitted* reference power (before alpha/h)
    y = add_awgn_with_reference_power(clean_signal=clean, reference_signal=x, snr_db=snr_db, rng=rng)

    return y, {"alpha": alpha, "h_real": h_real, "h_imag": h_imag, "cos_phi": cos_phi, "sin_phi": sin_phi}


def equalize_received_iq(
    y: torch.Tensor,
    aux: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Perfect-CSI equalization: undo alpha, complex h, and Doppler rotation."""
    batch_size, n_channel = y.shape
    n_pairs = n_channel // 2
    if n_pairs == 0:
        return y

    alpha = aux["alpha"].clamp(min=1e-8).unsqueeze(1)
    h_r = aux["h_real"].unsqueeze(1)
    h_i = aux["h_imag"].unsqueeze(1)

    # Undo Doppler phase rotation (inverse rotation uses -phi)
    cos_phi = aux.get("cos_phi", torch.ones((max(n_pairs, 1),), device=y.device))
    sin_phi = aux.get("sin_phi", torch.zeros((max(n_pairs, 1),), device=y.device))
    y_unrot = apply_phase_rotation_iq(y, cos_phi=cos_phi, sin_phi=-sin_phi)

    i = y_unrot[:, 0 : 2 * n_pairs : 2]
    q = y_unrot[:, 1 : 2 * n_pairs : 2]

    # Undo alpha scaling
    i = i / alpha
    q = q / alpha

    # Undo complex fading via multiply by conj(h) / |h|^2
    denom = (h_r**2 + h_i**2).clamp(min=1e-8)
    i_eq = (i * h_r + q * h_i) / denom
    q_eq = (q * h_r - i * h_i) / denom

    out = y.clone()
    out[:, 0 : 2 * n_pairs : 2] = i_eq
    out[:, 1 : 2 * n_pairs : 2] = q_eq
    return out


class Phase3Autoencoder(nn.Module):
    def __init__(self, M: int = 16, n_channel: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.M = M
        self.n_channel = n_channel
        self.k = int(np.log2(M))

        self.encoder = nn.Sequential(
            nn.Linear(M, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_channel),
        )

        self.decoder = nn.Sequential(
            nn.Linear(n_channel, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, M),
        )

    def forward(
        self,
        one_hot: torch.Tensor,
        snr_db: float,
        channel: str,
        use_path_loss: bool,
        distance_m: torch.Tensor,
        pl_cfg: PathLossConfig,
        doppler_hz: float = 0.0,
        symbol_period_s: float = 1e-3,
        equalize: bool = True,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # Encode
        x = self.encoder(one_hot)

        # Power normalization (average power ~ 1.0)
        x_norm = normalize_power(x, power=1.0)

        # Channel
        y, aux = mobile_channel(
            x=x_norm,
            snr_db=snr_db,
            channel=channel,
            use_path_loss=use_path_loss,
            distance_m=distance_m,
            pl_cfg=pl_cfg,
            doppler_hz=doppler_hz,
            symbol_period_s=symbol_period_s,
            rng=rng,
        )

        # Receiver-side equalization (perfect CSI) to match classical receiver blocks
        if equalize and channel in {"rayleigh", "awgn"}:
            y = equalize_received_iq(y, aux=aux)

        # Decode (logits -> softmax outside for loss stability)
        logits = self.decoder(y)

        return logits, x_norm, aux


def build_training_loader(M: int, repeats: int, batch_size: int) -> DataLoader:
    labels = torch.arange(M).repeat(repeats)
    one_hot = torch.zeros(len(labels), M)
    one_hot[torch.arange(len(labels)), labels] = 1

    dataset = TensorDataset(one_hot, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def train(
    model: Phase3Autoencoder,
    device: torch.device,
    epochs: int,
    lr: float,
    snr_train_db: float,
    channel: str,
    use_path_loss: bool,
    distance_m: float,
    d_min_m: float,
    d_max_m: float,
    random_distance: bool,
    pl_cfg: PathLossConfig,
    doppler_hz: float,
    symbol_period_s: float,
    equalize: bool,
    batch_size: int,
    repeats: int,
    seed: int,
) -> list[float]:
    model.to(device)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loader = build_training_loader(M=model.M, repeats=repeats, batch_size=batch_size)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    losses: list[float] = []

    for _ in tqdm(range(epochs), desc="Phase 3 training"):
        running = 0.0
        for one_hot, labels in loader:
            one_hot = one_hot.to(device)
            labels = labels.to(device)

            if random_distance:
                d = torch.empty((one_hot.shape[0],), device=device).uniform_(d_min_m, d_max_m, generator=rng)
            else:
                d = torch.full((one_hot.shape[0],), float(distance_m), device=device)

            optimizer.zero_grad()
            logits, _, _ = model(
                one_hot=one_hot,
                snr_db=snr_train_db,
                channel=channel,
                use_path_loss=use_path_loss,
                distance_m=d,
                pl_cfg=pl_cfg,
                doppler_hz=doppler_hz,
                symbol_period_s=symbol_period_s,
                equalize=equalize,
                rng=rng,
            )
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item())

        losses.append(running / len(loader))

    return losses


@torch.no_grad()
def evaluate_ber(
    model: Phase3Autoencoder,
    device: torch.device,
    snr_range_db: np.ndarray,
    num_samples: int,
    channel: str,
    use_path_loss: bool,
    distance_m: float,
    pl_cfg: PathLossConfig,
    doppler_hz: float,
    symbol_period_s: float,
    equalize: bool,
    seed: int,
) -> list[float]:
    model.to(device)
    model.eval()

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    ber_values: list[float] = []

    for snr_db in tqdm(snr_range_db, desc="Phase 3 eval (SNR)"):
        labels = torch.randint(0, model.M, (num_samples,), generator=rng, device=device)
        one_hot = torch.zeros(num_samples, model.M, device=device)
        one_hot[torch.arange(num_samples, device=device), labels] = 1

        d = torch.full((num_samples,), float(distance_m), device=device)

        logits, _, _ = model(
            one_hot=one_hot,
            snr_db=float(snr_db),
            channel=channel,
            use_path_loss=use_path_loss,
            distance_m=d,
            pl_cfg=pl_cfg,
            doppler_hz=doppler_hz,
            symbol_period_s=symbol_period_s,
            equalize=equalize,
            rng=rng,
        )
        preds = torch.argmax(logits, dim=1)

        ber, _ = calculate_ber_from_symbols(labels, preds, model.M)
        ber_values.append(ber)

    return ber_values


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: end-to-end autoencoder communication chain")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)

    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--n-channel", type=int, default=2)

    parser.add_argument("--snr-train", type=float, default=7.0)
    parser.add_argument("--snr-start", type=float, default=-4.0)
    parser.add_argument("--snr-stop", type=float, default=16.0)
    parser.add_argument("--snr-step", type=float, default=2.0)
    parser.add_argument("--test-samples", type=int, default=10000)

    parser.add_argument("--channel", choices=["awgn", "rayleigh"], default="rayleigh")

    parser.add_argument("--doppler-hz", type=float, default=0.0, help="Doppler frequency (Hz). 0 disables Doppler.")
    parser.add_argument("--symbol-period", type=float, default=1e-3, help="Symbol period (s) used for Doppler phase.")
    parser.add_argument("--no-equalize", action="store_true", help="Disable receiver equalization (perfect CSI).")

    parser.add_argument("--path-loss", action="store_true", help="Enable path loss attenuation")
    parser.add_argument("--distance", type=float, default=200.0, help="Distance (m) when not random")
    parser.add_argument("--random-distance", action="store_true", help="Sample distance per batch")
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)

    parser.add_argument("--pl-d0", type=float, default=30.0, help="PL(d0) in dB")
    parser.add_argument("--d0", type=float, default=1.0, help="Reference distance d0 (m)")
    parser.add_argument("--pl-exp", type=float, default=3.5, help="Path loss exponent n")
    parser.add_argument("--shadow-std", type=float, default=0.0, help="Shadowing std-dev in dB")

    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--outdir", type=str, default="report")

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cpu" if args.no_gpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    pl_cfg = PathLossConfig(d0_m=args.d0, pl_d0_db=args.pl_d0, n=args.pl_exp, shadow_std_db=args.shadow_std)

    print("=" * 60)
    print("Phase 3: Autoencoder Transmitter...Mobile Channel...Receiver")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"M={args.M}, n_channel={args.n_channel}, hidden_dim={args.hidden_dim}")
    print(f"Channel: {args.channel}")
    if args.doppler_hz != 0.0:
        print(f"Doppler: {args.doppler_hz} Hz (Ts={args.symbol_period} s)")
    print(f"Equalization: {not bool(args.no_equalize)}")
    print(f"Path loss: {bool(args.path_loss)}")
    if args.path_loss:
        if args.random_distance:
            print(f"Distance: random in [{args.d_min}, {args.d_max}] m")
        else:
            print(f"Distance: fixed at {args.distance} m")
        print(f"PL params: d0={pl_cfg.d0_m} m, PL(d0)={pl_cfg.pl_d0_db} dB, n={pl_cfg.n}, shadow_std={pl_cfg.shadow_std_db} dB")
    print(f"Train SNR: {args.snr_train} dB")
    print("=" * 60)

    model = Phase3Autoencoder(M=args.M, n_channel=args.n_channel, hidden_dim=args.hidden_dim)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    losses = train(
        model=model,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        snr_train_db=args.snr_train,
        channel=args.channel,
        use_path_loss=args.path_loss,
        distance_m=args.distance,
        d_min_m=args.d_min,
        d_max_m=args.d_max,
        random_distance=args.random_distance,
        pl_cfg=pl_cfg,
        doppler_hz=args.doppler_hz,
        symbol_period_s=args.symbol_period,
        equalize=(not args.no_equalize),
        batch_size=args.batch_size,
        repeats=1000,
        seed=args.seed,
    )

    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Phase 3 training convergence")
    plt.grid(True, alpha=0.3)
    train_path = os.path.join(args.outdir, "phase3_training_curve.png")
    plt.savefig(train_path, dpi=150, bbox_inches="tight")
    plt.close()

    snr_range = np.arange(args.snr_start, args.snr_stop + 1e-9, args.snr_step)
    ber = evaluate_ber(
        model=model,
        device=device,
        snr_range_db=snr_range,
        num_samples=args.test_samples,
        channel=args.channel,
        use_path_loss=args.path_loss,
        distance_m=args.distance,
        pl_cfg=pl_cfg,
        doppler_hz=args.doppler_hz,
        symbol_period_s=args.symbol_period,
        equalize=(not args.no_equalize),
        seed=args.seed + 1,
    )

    # Plot BER
    plt.figure(figsize=(12, 7))
    plt.semilogy(snr_range, ber, marker="o", linewidth=2)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    pl_title = "with path loss" if args.path_loss else "no path loss"
    plt.title(f"Phase 3 BER vs SNR ({args.channel}, {pl_title})")
    plt.grid(True, which="both", alpha=0.3)
    plt.ylim([1e-6, 1])
    ber_path = os.path.join(args.outdir, "phase3_ber.png")
    plt.savefig(ber_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Save CSV
    try:
        import pandas as pd

        df = pd.DataFrame({"SNR_dB": snr_range.tolist(), "BER": ber})
        df.to_csv(os.path.join(args.outdir, "phase3_results.csv"), index=False)
    except Exception:
        # pandas is in requirements; keep script robust if missing.
        pass

    print(f"Saved: {train_path}")
    print(f"Saved: {ber_path}")
    print(f"Saved: {os.path.join(args.outdir, 'phase3_results.csv')}")


if __name__ == "__main__":
    main()
