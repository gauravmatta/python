import os
import re
import torch
import torchaudio

# --- Patch: force all torch.load calls to map to CPU first.
# Chatterbox's checkpoints have CUDA-tagged storage; on an XPU-only
# torch build, torch.cuda.is_available() is False, so the default
# restore path errors before remapping. Forcing map_location="cpu"
# here sidesteps that — the library's own .to(device) calls (already
# present after each load) then move tensors to XPU correctly.
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs["map_location"] = "cpu"
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained(device="xpu")

with open("sample/text/readh.txt", "r", encoding="utf-8") as f:
    text = f.read()
sentences = re.split(r'(?<=[।.!?])\s+', text.strip())
sentences = [s for s in sentences if s]
wavs = []
for i, sentence in enumerate(sentences):
    print(f"Generating {i+1}/{len(sentences)}: {sentence[:40]}...")
    torch.xpu.empty_cache()
    try:
        with torch.autocast("xpu", dtype=torch.float16):
            wav = model.generate(
                sentence,
                language_id="hi",
                audio_prompt_path="sample/voice/sample.wav",
            )
        wavs.append(wav)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  OOM on sentence {i+1}, skipping")
            torch.xpu.empty_cache()
            continue
        raise

final_wav = torch.cat(wavs, dim=-1)
print("Model sample rate:", model.sr)
torchaudio.save("output.wav", final_wav, model.sr)