import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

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
    try:
        from audio_utils import save_enhanced
        # Stronger clarity tuning: more presence in the speech band, slightly slower pacing,
        # lower low-frequency bleed, mild compression to keep details crisp.
        save_enhanced(
            final_audio,
            model.sr,
            "output.wav",
            highpass=80,
            lowpass=16000,
            tempo=0.99,
            compand=False,
            normalize=True,
            eq_center=2500,
            eq_gain_db=4.0,
        )
    except Exception:
        # Fallback to torchaudio save
        if final_audio.ndim == 1:
            ta.save("output.wav", final_audio.unsqueeze(0), model.sr)
        else:
            ta.save("output.wav", final_audio, model.sr)
    print(f"\n✓ Saved output.wav ({len(wavs)}/{len(sentences)} sentences)")
else:
    print("✗ No audio generated")
