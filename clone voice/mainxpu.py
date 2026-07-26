import os
import re
import torch
import torchaudio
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