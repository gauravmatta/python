import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# Show transformer details for invalid generation flags (helps debug unexpected kwargs)
os.environ["TRANSFORMERS_VERBOSITY"] = "info"

import re
import sys
import torch

# Monkey-patch perth to provide a mock watermarker if not present
class MockWatermarker:
    def apply_watermark(self, audio, **kwargs):
        return audio

try:
    import perth
    if not hasattr(perth, 'PerthImplicitWatermarker'):
        try:
            from perth.perth_net.perth_net_implicit.perth_watermarker import PerthImplicitWatermarker
            perth.PerthImplicitWatermarker = PerthImplicitWatermarker
        except Exception:
            perth.PerthImplicitWatermarker = MockWatermarker
except Exception:
    class MockPerthModule:
        PerthImplicitWatermarker = MockWatermarker
    sys.modules['perth'] = MockPerthModule()

try:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
except ImportError as exc:
    raise SystemExit(
        "Chatterbox import failed. Install a NumPy version compatible with numba/librosa: python -m pip install 'numpy<2.5'"
    ) from exc

import torchaudio as ta

# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}... (this may take a moment)")
model = ChatterboxMultilingualTTS.from_pretrained(device=device)
print(f"✓ Model loaded on {device.upper()} (sample rate: {model.sr}Hz)")

# Read English text
with open("sample/text/read.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split sentences using English punctuation only
sentences = re.split(r'(?<=[.!?])\s+', text.strip())
sentences = [s for s in sentences if s]

print(f"Processing {len(sentences)} sentences...")
wavs = []
for i, sentence in enumerate(sentences):
    print(f"[{i+1}/{len(sentences)}] {sentence[:50]}...")
    torch.cuda.empty_cache()
    try:
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                wav = model.generate(
                    sentence,
                    language_id="en",
                    audio_prompt_path="sample/voice/sample.wav",
                )
        else:
            wav = model.generate(
                sentence,
                language_id="en",
                audio_prompt_path="sample/voice/sample.wav",
            )
        wavs.append(wav)
    except torch.cuda.OutOfMemoryError:
        print(f"  ⚠ OOM on sentence {i+1}, skipping")
        torch.cuda.empty_cache()
        continue
    except Exception as e:
        print(f"  ⚠ Error on sentence {i+1}: {str(e)[:120]}")
        torch.cuda.empty_cache()
        continue

if wavs:
    # concatenate along time dimension (assumes shape [1, T] or [C, T])
    final_audio = torch.cat(wavs, dim=-1)
    import tempfile
    tmp_wav = None
    try:
        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        # Desired playback tempo: <1.0 slows down, >1.0 speeds up. Make speech a bit slower.
        tempo_value = 0.92
        try:
            from audio_utils import save_enhanced
            # Enhanced clarity: stronger presence boost, mild companding, and controlled tempo to match sample.
            save_enhanced(
                final_audio,
                model.sr,
                tmp_wav,
                highpass=80,
                lowpass=14000,
                tempo=tempo_value,
                compand=True,
                normalize=True,
                eq_center=2000,
                eq_gain_db=6.0,
            )
        except Exception:
            # Fallback: apply SOX-like effects via torchaudio.sox_effects to improve clarity and match sample tone.
            if final_audio.ndim == 1:
                wave = final_audio.unsqueeze(0)
            else:
                wave = final_audio

            try:
                effects = [
                    ["tempo", str(tempo_value)],
                    ["highpass", "80"],
                    ["lowpass", "14000"],
                    ["equalizer", "2000", "1.0", "6.0"],
                    ["gain", "-n", "-3"]
                ]
                processed_wave, out_sr = ta.sox_effects.apply_effects_tensor(wave, model.sr, effects)
                # apply_effects_tensor returns (waveform, sample_rate)
                # save with the model's sample rate for compatibility
                ta.save(tmp_wav, processed_wave, model.sr)
            except Exception:
                # If sox effects aren't available, fall back to resampling tempo trick
                if abs(tempo_value - 1.0) < 1e-6:
                    ta.save(tmp_wav, wave, model.sr)
                else:
                    factor = 1.0 / tempo_value
                    new_sr = max(1, int(model.sr * factor))
                    try:
                        resampler = ta.transforms.Resample(orig_freq=model.sr, new_freq=new_sr)
                        resampled = resampler(wave)
                        ta.save(tmp_wav, resampled, model.sr)
                    except Exception:
                        ta.save(tmp_wav, wave, model.sr)

        out_mp3 = "output.mp3"
        converted = False
        # Preferred conversion using pydub (requires ffmpeg)
        try:
            from pydub import AudioSegment
            AudioSegment.from_wav(tmp_wav).export(out_mp3, format="mp3", bitrate="256k")
            converted = True
        except Exception:
            # Fallback: try torchaudio save with mp3 format (depends on build)
            try:
                wav_waveform, sr = ta.load(tmp_wav)
                ta.save(out_mp3, wav_waveform, sr, format="mp3")
                converted = True
            except Exception as e:
                print(f"⚠ Failed to convert to MP3: {e}")
                converted = False

        if converted:
            try:
                os.remove(tmp_wav)
            except Exception:
                pass
            print(f"\n✓ Saved {out_mp3} ({len(wavs)}/{len(sentences)} sentences)")
        else:
            print(f"\n✓ Saved {tmp_wav} (MP3 conversion failed) ({len(wavs)}/{len(sentences)} sentences)")
    except Exception as e:
        print(f"✗ Failed to save audio: {e}")
else:
    print("✗ No audio generated")
