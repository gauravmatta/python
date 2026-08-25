import torch
import torchaudio

# Prefer sox effects when available; fall back to librosa+scipy processing.
try:
    from torchaudio.sox_effects import apply_effects_tensor  # type: ignore
    _HAS_SOX = True
except Exception:
    _HAS_SOX = False


def _enhance_with_sox(wav: torch.Tensor, sr: int, highpass: int, lowpass: int, tempo: float, compand: bool, normalize: bool, eq_center: int = 2500, eq_gain_db: float = 6.0):
    # Mirror previous sox-based approach
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)

    nyquist = sr // 2
    lp = min(int(lowpass), max(0, nyquist - 1)) if nyquist > 1 else int(lowpass)

    effects = [["highpass", str(int(highpass))], ["lowpass", str(int(lp))]]
    if tempo is not None and abs(float(tempo) - 1.0) > 1e-6:
        effects.append(["tempo", str(float(tempo))])
    if compand:
        effects.append(["compand", "0.3,1", "6:-70,-60,-20 -5 -90 0.2"])
    # Add mild presence boost with sox equalizer if requested
    if eq_gain_db is not None and abs(float(eq_gain_db)) > 0.01:
        # equalizer frequency Q gain (use Q=1.0 for moderate bandwidth)
        effects.append(["equalizer", str(int(eq_center)), "1.0", str(float(eq_gain_db))])
    if normalize:
        effects.append(["gain", "-n"])

    enhanced, out_sr = apply_effects_tensor(wav, sr, effects)
    return enhanced


def _enhance_with_librosa(wav: torch.Tensor, sr: int, highpass: int, lowpass: int, tempo: float, compand: bool, normalize: bool, eq_center: int = 2500, eq_gain_db: float = 6.0):
    import numpy as np
    import librosa
    from scipy.signal import butter, filtfilt

    # Ensure (channels, samples)
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)

    wav_np = wav.cpu().numpy()

    def _butter_filter_one(y, sr, cutoff, btype, order=4):
        nyq = 0.5 * sr
        if cutoff <= 0 or cutoff >= nyq:
            return y
        norm = cutoff / nyq
        b, a = butter(order, norm, btype=btype)
        try:
            return filtfilt(b, a, y)
        except Exception:
            # filtfilt can fail on very short signals; fall back to lfilter
            from scipy.signal import lfilter

            return lfilter(b, a, y)

    processed_channels = []
    for ch in range(wav_np.shape[0]):
        y = wav_np[ch].astype('float32')
        # Highpass then lowpass
        if highpass and highpass > 0:
            y = _butter_filter_one(y, sr, highpass, 'highpass', order=2)
        if lowpass and lowpass > 0:
            nyq = sr // 2
            lp_val = min(int(lowpass), max(0, nyq - 1)) if nyq > 1 else int(lowpass)
            y = _butter_filter_one(y, sr, lp_val, 'lowpass', order=4)

        # Time-stretch using librosa (rate <1 slows down)
        if tempo is not None and abs(float(tempo) - 1.0) > 1e-6:
            # librosa expects mono; it returns float32 array
            try:
                y = librosa.effects.time_stretch(y, rate=float(tempo))
            except Exception:
                # If time_stretch fails (very short signal), skip it
                pass

        # Mild compression: soft clipping via tanh (fallback simple compressor)
        if compand:
            y = np.tanh(y * 1.2)

        # Apply simple band boost around eq_center if requested
        if eq_gain_db is not None and abs(float(eq_gain_db)) > 0.01:
            from scipy.signal import butter, filtfilt
            center = float(eq_center)
            # define band around center (octave-ish width)
            lowcut = max(10.0, center / 1.5)
            highcut = min(sr // 2 - 1, center * 1.5)
            if lowcut < highcut:
                b_bp, a_bp = butter(2, [lowcut / (0.5 * sr), highcut / (0.5 * sr)], btype='band')
                try:
                    band = filtfilt(b_bp, a_bp, y)
                except Exception:
                    from scipy.signal import lfilter
                    band = lfilter(b_bp, a_bp, y)
                gain_lin = 10 ** (float(eq_gain_db) / 20.0)
                # add boosted band scaled by (gain_lin - 1)
                y = y + (gain_lin - 1.0) * band

        # Normalize to peak -0.01
        if normalize:
            peak = max(1e-8, np.max(np.abs(y)))
            y = y / peak * 0.99

        processed_channels.append(y)

    # After time-stretch, channels may differ in length; pad/truncate to max length
    max_len = max(c.shape[0] for c in processed_channels)
    out = np.zeros((len(processed_channels), max_len), dtype='float32')
    for i, c in enumerate(processed_channels):
        L = c.shape[0]
        if L < max_len:
            out[i, :L] = c
        else:
            out[i, :] = c[:max_len]

    return torch.from_numpy(out)


def enhance_audio_tensor(wav: torch.Tensor, sr: int, highpass: int = 80, lowpass: int = 14000, tempo: float = 0.95, compand: bool = True, normalize: bool = True, eq_center: int = 2500, eq_gain_db: float = 6.0) -> torch.Tensor:
    """Enhance waveform with either sox (fast) or librosa/scipy fallback.

    tempo: <1.0 slows down, >1.0 speeds up. Default 0.95 (5% slower).
    """
    if not isinstance(wav, torch.Tensor):
        wav = torch.tensor(wav)

    # Use sox effects if available (preferred)
    if _HAS_SOX:
        return _enhance_with_sox(wav, sr, highpass, lowpass, tempo, compand, normalize, eq_center=eq_center, eq_gain_db=eq_gain_db)

    # Else use librosa+scipy fallback
    return _enhance_with_librosa(wav, sr, highpass, lowpass, tempo, compand, normalize, eq_center=eq_center, eq_gain_db=eq_gain_db)


def save_enhanced(wav: torch.Tensor, sr: int, out_path: str, **kwargs):
    """Enhance and save to out_path (overwrites if exists).

    kwargs are forwarded to enhance_audio_tensor (tempo, compand, etc.).
    Supports additional eq_center and eq_gain_db kwargs for presence boost.
    """
    """Enhance and save to out_path (overwrites if exists).

    kwargs are forwarded to enhance_audio_tensor (tempo, compand, etc.).
    """
    enhanced = enhance_audio_tensor(wav, sr, **kwargs)
    # Ensure CPU tensor for saving
    torchaudio.save(out_path, enhanced.cpu(), sr)
