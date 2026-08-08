import os
import re
import torch
import torchaudio
import numpy as np
import openvino as ov

# --- Patch: force checkpoint loads to CPU (same reason as before —
# checkpoints have CUDA-tagged storage)
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs["map_location"] = "cpu"
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# Step 1: Load the full model on CPU — needed as the source for conversion
print("Loading model on CPU...")
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
model.eval()

core = ov.Core()
print("Available OpenVINO devices:", core.available_devices)
# Expect to see 'NPU' listed here if drivers are correctly installed.
# If NPU isn't listed, none of the rest of this matters — fix that first:
#   python3 -c "import openvino as ov; print(ov.Core().available_devices)"

# ------------------------------------------------------------------
# Step 2: Identify the actual submodules.
# I'm inferring likely attribute names (ve = voice encoder, t3 = text-to-token
# model, s3gen = flow-matching vocoder) based on the checkpoint filenames
# you showed earlier (s3gen.pt). VERIFY these against your actual model:
print(model)
# Run this and look at the printed module tree — the exact attribute names
# and submodule boundaries may differ from my guesses below.
# ------------------------------------------------------------------

CACHE_DIR = "ov_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def convert_and_compile(torch_module, example_inputs, name, device="NPU"):
    """
    Convert a torch submodule to OpenVINO IR and compile for the target device.
    example_inputs: tuple of tensors matching the module's forward() signature.
    """
    ir_path = os.path.join(CACHE_DIR, f"{name}.xml")
    if os.path.exists(ir_path):
        ov_model = core.read_model(ir_path)
    else:
        torch_module.eval()
        with torch.no_grad():
            ov_model = ov.convert_model(torch_module, example_input=example_inputs)
        ov.save_model(ov_model, ir_path)
    try:
        compiled = core.compile_model(ov_model, device)
    except Exception as e:
        print(f"  Failed to compile {name} for {device}: {e}")
        print(f"  Falling back to CPU for {name}")
        compiled = core.compile_model(ov_model, "CPU")
    return compiled

# ------------------------------------------------------------------
# Step 3: Build example inputs for each submodule.
# This is the part I genuinely cannot write correctly without seeing
# the actual forward() signatures — shapes and dtypes must match exactly
# what each submodule expects. Placeholder shapes below WILL be wrong;
# treat them as a template to fill in after inspecting the model:
#
# e.g. if model.ve expects a mel-spectrogram tensor:
#   example_ve_input = (torch.randn(1, 80, 300),)
#   ve_compiled = convert_and_compile(model.ve, example_ve_input, "voice_encoder")
#
# e.g. if model.t3 expects token ids:
#   example_t3_input = (torch.randint(0, 1000, (1, 50)),)
#   t3_compiled = convert_and_compile(model.t3, example_t3_input, "t3_model")
#
# e.g. if model.s3gen expects token/embedding sequences:
#   example_s3gen_input = (torch.randn(1, 512, 100),)
#   s3gen_compiled = convert_and_compile(model.s3gen, example_s3gen_input, "s3gen_vocoder")
# ------------------------------------------------------------------

raise NotImplementedError(
    "Fill in the example_inputs and submodule names above by first "
    "running `print(model)` and inspecting each submodule's forward() "
    "signature (via the chatterbox source on your machine, e.g. "
    "site-packages/chatterbox/mtl_tts.py and its imported model files). "
    "Then convert each piece, then replace the calls inside model.generate() "
    "with your compiled OpenVINO models — which requires either monkey-"
    "patching each submodule's forward() to call compiled.infer_new_request() "
    "instead, or forking chatterbox's generate() method entirely."
)