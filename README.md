# Intel NPU Local LLM Setup Guide

Running local LLMs on Intel Core Ultra NPU (Intel AI Boost) using OpenVINO.

## Hardware
- **CPU**: Intel Core Ultra 7 255H (Meteor Lake)
- **NPU**: Intel AI Boost (detected as `NPU` in OpenVINO)
- **RAM**: 32 GB

## Quick Start

### 1. Install Dependencies
```bash
pip install --user openvino openvino-tokenizers optimum-intel==1.22.0 transformers==4.48.3 huggingface_hub
```

### 2. Verify NPU Detection
```bash
python -c "import openvino as ov; core = ov.Core(); print('Devices:', core.available_devices)"
# Should show: ['CPU', 'GPU', 'NPU']
```

### 3. Run the Chat Script
```bash
cd D:\Bold\Infrastructure\NPU
python run_npu.py
```

**First run**: Downloads model (~2.3GB) + compiles for NPU (~30-60s)  
**Subsequent runs**: Uses cached model (instant startup)

## Models Tested

| Model | Size | Model ID | Notes |
|-------|------|----------|-------|
| Phi-3-mini | 3.8B | `microsoft/Phi-3-mini-4k-instruct` | Default, fast |
| Phi-3.5-mini | 3.8B | `microsoft/Phi-3.5-mini-instruct` | Better quality |
| Llama-3.2-1B | 1B | `meta-llama/Llama-3.2-1B-Instruct` | Fastest, lower quality |
| Gemma-2-2B | 2B | `google/gemma-2-2b-it` | Good balance |

To change model, edit `model_id` in `run_npu.py`.

## Pre-Export Model (Recommended)

Export once, run instantly forever:
```bash
python -c "
from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer

model_id = 'microsoft/Phi-3-mini-4k-instruct'
model = OVModelForCausalLM.from_pretrained(model_id, export=True, device='NPU', ov_config={'CACHE_DIR': './ov_cache'})
tokenizer = AutoTokenizer.from_pretrained(model_id)
model.save_pretrained('./phi3-npu')
tokenizer.save_pretrained('./phi3-npu')
print('Exported to ./phi3-npu')
"
```

Then use local model:
```python
model = OVModelForCausalLM.from_pretrained('./phi3-npu', device='NPU', ov_config={'CACHE_DIR': './ov_cache'})
```

## NPU Optimization Config

```python
ov_config = {
    "CACHE_DIR": "./ov_cache",           # Cache compiled model
    "PERFORMANCE_HINT": "LATENCY",       # Optimize for low latency
    "INFERENCE_PRECISION_HINT": "f16",   # Use FP16 (less memory)
    "NPU_COMPILER_TYPE": "DRIVER"        # Use driver compiler
}
model = OVModelForCausalLM.from_pretrained(model_id, export=True, device="NPU", ov_config=ov_config)
```

## Troubleshooting

### "OpenVINO version 2025.4.0 or higher required"
```bash
pip install --user optimum-intel==1.22.0 transformers==4.48.3
```
Use older optimum-intel compatible with OpenVINO 2025.3.

### NPU Not Detected
1. Update Intel AI Boost driver from Windows Update or manufacturer
2. Check Device Manager → System Devices → "Intel AI Boost"
3. Reinstall OpenVINO: `pip install --user --force-reinstall openvino`

### Out of Memory
- Use smaller model (Llama-3.2-1B, Gemma-2-2B)
- Add `"INFERENCE_PRECISION_HINT": "f16"` to ov_config
- Close other applications

### Slow First Run
Normal - model compilation caches to `./ov_cache`. Subsequent runs are fast.

### Symlink Warning (Windows)
```bash
# Run as Administrator OR enable Developer Mode
# Settings → Privacy & Security → Developer Mode → On
```

## Project Structure
```
D:\Bold\Infrastructure\NPU\
├── run_npu.py          # Main chat script
├── phi3-npu/           # Exported model (after pre-export)
├── ov_cache/           # Compiled model cache
└── README.md           # This file
```

## Useful Commands

```bash
# Check installed versions
pip list | findstr -i "openvino\|optimum\|transformers"

# Clear cache and recompile
rmdir /s ov_cache

# Test NPU inference speed
python -c "
import time, openvino as ov
core = ov.Core()
model = core.read_model('./phi3-npu/openvino_model.xml')
compiled = core.compile_model(model, 'NPU')
print('NPU compilation successful')
"
```

## Resources
- [OpenVINO NPU Documentation](https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/npu.html)
- [Optimum-Intel Examples](https://github.com/huggingface/optimum-intel/tree/main/examples)
- [Phi-3 Model Card](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)

## Notes
- Python 3.9+ required
- First run requires internet (downloads model)
- Model stays local after first download
- NPU provides 10-20x speedup over CPU for inference