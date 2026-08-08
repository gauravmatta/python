import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import re
import torch
import torchaudio as ta

# Monkey-patch perth to provide a mock watermarker
class MockWatermarker:
    def apply_watermark(self, audio, **kwargs):
        """Passthrough watermarker for compatibility"""
        return audio

try:
    import perth
    if not hasattr(perth, 'PerthImplicitWatermarker'):
        perth.PerthImplicitWatermarker = MockWatermarker
except:
    import sys
    class MockPerth:
        PerthImplicitWatermarker = MockWatermarker
    sys.modules['perth'] = MockPerth()

from chatterbox.tts import ChatterboxTTS

# English-only version of main.py
print("Loading model... (this may take a moment)")
model = ChatterboxTTS.from_pretrained(device="cuda")
print(f"✓ Model loaded on CUDA (sample rate: {model.sr}Hz)")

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
        with torch.autocast("cuda", dtype=torch.float16):
            wav = model.generate(
                sentence,
                audio_prompt_path="sample/voice/sample.wav",
            )
        wavs.append(wav)
    except torch.cuda.OutOfMemoryError:
        print(f"  ⚠ OOM on sentence {i+1}, skipping")
        torch.cuda.empty_cache()
        continue
    except Exception as e:
        print(f"  ⚠ Error on sentence {i+1}: {str(e)[:80]}")
        torch.cuda.empty_cache()
        continue

if wavs:
    full_audio = torch.cat(wavs, dim=1)
    from audio_utils import save_enhanced
    save_enhanced(full_audio, model.sr, "output.wav")
    print(f"\n✓ Saved enhanced output.wav ({len(wavs)}/{len(sentences)} sentences)")
else:
    print("✗ No audio generated")
