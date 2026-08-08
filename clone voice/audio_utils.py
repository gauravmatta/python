import torch
import torchaudio
from torchaudio.sox_effects import apply_effects_tensor


def enhance_audio_tensor(
    wav: torch.Tensor,
    sr: int,
    highpass: int = 80,
    lowpass: int = 14000,
    tempo: float = 0.95,
    compand: bool = True,
    normalize: bool = True,
) -> torch.Tensor:
    """Apply sox-based post-processing to improve clarity and slow tempo.

    Steps applied (in order):
    - Ensure shape is (channels, samples)
    - High-pass to remove low-frequency rumble
    - Low-pass to reduce high-frequency hiss (clipped to Nyquist)
    - Tempo (time-stretch) to slow/speed speech without changing pitch
    - Optional companding to even out dynamics (improves intelligibility)
    - Optional peak normalization using sox gain -n

    tempo: <1.0 slows down, >1.0 speeds up. Default 0.95 (5% slower).
    Returns enhanced waveform tensor (channels, samples).
    """
    if not isinstance(wav, torch.Tensor):
        wav = torch.tensor(wav)

    if wav.dim() == 1:
        wav = wav.unsqueeze(0)

    # Clip lowpass to Nyquist
    nyquist = sr // 2
    lp = min(int(lowpass), max(0, nyquist - 1)) if nyquist > 1 else int(lowpass)

    effects = [
        ["highpass", str(int(highpass))],
        ["lowpass", str(int(lp))],
    ]

    # Apply tempo if requested (sox tempo: factor <1 slows down)
    if tempo is not None and abs(float(tempo) - 1.0) > 1e-6:
        effects.append(["tempo", str(float(tempo))])

    if compand:
        # Mild compand settings to improve intelligibility
        effects.append(["compand", "0.3,1", "6:-70,-60,-20 -5 -90 0.2"])

    if normalize:
        # -n tells sox to normalize audio to 0 dBFS
        effects.append(["gain", "-n"])

    enhanced, out_sr = apply_effects_tensor(wav, sr, effects)
    return enhanced


def save_enhanced(wav: torch.Tensor, sr: int, out_path: str, **kwargs):
    """Enhance and save to out_path (overwrites if exists).

    kwargs are forwarded to enhance_audio_tensor (tempo, compand, etc.).
    """
    enhanced = enhance_audio_tensor(wav, sr, **kwargs)
    # Ensure CPU tensor for saving
    torchaudio.save(out_path, enhanced.cpu(), sr)
