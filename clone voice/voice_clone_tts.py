"""
Voice cloning TTS - Convert JSON text to speech using output.wav as voice reference.

This script analyzes the sample voice from output.wav and applies matching
audio processing to generated speech.

Usage:
    python voice_clone_tts.py [--json-file <path>] [--output <path>] [--sample <sample_path>]
"""

import json
import argparse
import torch
import torchaudio
import numpy as np
from pathlib import Path
from scipy import signal
try:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    _HAS_CHATTERBOX = True
except Exception:
    ChatterboxMultilingualTTS = None
    _HAS_CHATTERBOX = False
    # Chatterbox may require older numpy/numba; fallback to pyttsx3 if unavailable



def analyze_voice_characteristics(sample_wav: str) -> dict:
    """Analyze acoustic characteristics of a voice sample."""
    print(f"📊 Analyzing voice from: {sample_wav}")

    wav, sr = torchaudio.load(sample_wav)
    wav_np = wav.numpy().flatten()

    duration = len(wav_np) / sr
    rms_energy = np.sqrt(np.mean(wav_np ** 2))
    peak_amplitude = np.max(np.abs(wav_np))

    characteristics = {
        'sample_file': sample_wav,
        'duration_sec': float(duration),
        'sample_rate': sr,
        'channels': wav.shape[0],
        'rms_energy': float(rms_energy),
        'peak_amplitude': float(peak_amplitude),
    }

    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample Rate: {sr} Hz")
    print(f"  RMS Energy: {rms_energy:.4f}")
    print(f"  Peak Amplitude: {peak_amplitude:.4f}")

    return characteristics


def apply_voice_matching(audio_np: np.ndarray, sr: int, sample_characteristics: dict) -> np.ndarray:
    """Apply audio processing to match sample voice characteristics."""
    processed = np.copy(audio_np)

    # High-pass filter to remove rumble
    sos = signal.butter(4, 80, 'hp', fs=sr, output='sos')
    processed = signal.sosfilt(sos, processed)

    # Low-pass filter (use Nyquist-aware frequency)
    nyquist = sr / 2.0
    lp_freq = min(10000, int(nyquist * 0.95))
    if lp_freq > 100:
        sos = signal.butter(4, lp_freq, 'lp', fs=sr, output='sos')
        processed = signal.sosfilt(sos, processed)

    # Match energy level
    target_rms = sample_characteristics['rms_energy']
    current_rms = np.sqrt(np.mean(processed ** 2))
    if current_rms > 1e-6:
        processed = processed * (target_rms / current_rms)

    # Soft compression for dynamic control
    threshold = np.percentile(np.abs(processed), 80)
    if threshold > 0:
        mask = np.abs(processed) > threshold
        processed[mask] = np.sign(processed[mask]) * (threshold + (np.abs(processed[mask]) - threshold) * 0.5)

    # Normalize peak
    peak = np.max(np.abs(processed))
    if peak > 0:
        processed = processed / peak * 0.95

    return processed


def clone_voice_to_speech(text: str, output_file: str, sample_wav: str, voice_characteristics: dict) -> None:
    """Generate speech using ChatterboxMultilingualTTS conditioned on a sample voice.

    Falls back to pyttsx3 generation + matching if Chatterbox is unavailable.
    """
    print(f"\n🎙️  Generating speech similar to: {sample_wav}")

    # Prefer Chatterbox if available
    if _HAS_CHATTERBOX:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    wav = model.generate(text, language_id="hi", audio_prompt_path=sample_wav)
            else:
                wav = model.generate(text, language_id="hi", audio_prompt_path=sample_wav)
        except Exception as e:
            print(f"✗ Chatterbox generation failed: {e}. Falling back to local TTS.")
            _HAS_CHATTERBOX_LOCAL = False
        else:
            # Normalize tensor shape
            if isinstance(wav, np.ndarray):
                wav = torch.from_numpy(wav)
            if isinstance(wav, torch.Tensor) and wav.dim() == 1:
                wav = wav.unsqueeze(0)

            gen_sr = getattr(model, "sr", 24000)
            gen_np = wav.cpu().numpy().flatten()

            # Match energy
            target_rms = voice_characteristics.get('rms_energy', None)
            if target_rms is not None:
                current_rms = np.sqrt(np.mean(gen_np ** 2))
                if current_rms > 1e-6:
                    gen_np = gen_np * (target_rms / current_rms)

            output_tensor = torch.from_numpy(gen_np).unsqueeze(0).float()
            torchaudio.save(output_file, output_tensor, gen_sr)
            size = Path(output_file).stat().st_size if Path(output_file).exists() else 0
            print(f"  ✓ Saved to {output_file} ({size // 1024} KB)\n")
            return

    # Fallback path: use pyttsx3 to synthesize then apply matching
    print("⚠️  Chatterbox not available or failed — falling back to pyttsx3 generation")
    try:
        import pyttsx3
    except Exception as e:
        print(f"✗ pyttsx3 not available: {e}")
        return

    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    # Try to pick a Hindi voice if available
    try:
        engine.setProperty('voice', voices[54].id)
    except Exception:
        pass
    engine.setProperty('rate', 120)
    engine.setProperty('volume', 0.95)

    temp_tts = "/tmp/temp_tts.wav"
    engine.save_to_file(text, temp_tts)
    engine.runAndWait()
    engine.stop()

    if not Path(temp_tts).exists():
        print(f"✗ Failed to generate TTS via pyttsx3")
        return

    gen_wav, gen_sr = torchaudio.load(temp_tts)
    gen_np = gen_wav.numpy().flatten()

    # Resample to sample_characteristics rate if needed
    target_sr = int(voice_characteristics.get('sample_rate', gen_sr))
    if gen_sr != target_sr:
        resampler = torchaudio.transforms.Resample(gen_sr, target_sr)
        gen_wav = resampler(gen_wav)
        gen_np = gen_wav.numpy().flatten()
        gen_sr = target_sr

    processed_np = apply_voice_matching(gen_np, gen_sr, voice_characteristics)

    output_tensor = torch.from_numpy(processed_np).unsqueeze(0).float()
    torchaudio.save(output_file, output_tensor, gen_sr)

    size = Path(output_file).stat().st_size if Path(output_file).exists() else 0
    print(f"  ✓ Saved fallback TTS to {output_file} ({size // 1024} KB)\n")



def voice_clone_json_to_speech(json_file: str, output_file: str, sample_wav: str, field: str = "introduction") -> None:
    """Read JSON text and convert to speech using voice cloning."""
    characteristics = analyze_voice_characteristics(sample_wav)

    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"✗ JSON file not found: {json_file}")
        return
    except json.JSONDecodeError as e:
        print(f"✗ Invalid JSON: {e}")
        return

    if field not in data:
        print(f"✗ Field '{field}' not found in JSON")
        return

    text = data[field]
    if not isinstance(text, str):
        print(f"✗ Field '{field}' is not a string")
        return

    print(f"📖 Text ({len(text)} chars): {text[:80]}...\n")
    clone_voice_to_speech(text, output_file, sample_wav, characteristics)


def main():
    parser = argparse.ArgumentParser(description='Voice cloning TTS')
    parser.add_argument('--json-file', default='./sample/rm/rm.json')
    parser.add_argument('--output', default='./output_intro_cloned.wav')
    parser.add_argument('--field', default='introduction')
    parser.add_argument('--sample', default='./sample/voice/sample.wav')
    parser.add_argument('--analyze-only', action='store_true')

    args = parser.parse_args()

    if args.analyze_only:
        analyze_voice_characteristics(args.sample)
        return

    voice_clone_json_to_speech(args.json_file, args.output, args.sample, args.field)


if __name__ == '__main__':
    main()
