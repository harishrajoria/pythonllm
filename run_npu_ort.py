# run_npu_ort.py - ONNX Runtime with OpenVINO EP for NPU
import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np
from pathlib import Path

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

print("Creating ONNX Runtime session with OpenVINO NPU...")
# Configure OpenVINO EP for NPU
providers = [
    ('OpenVINOExecutionProvider', {
        'device_type': 'NPU',
        'cache_dir': './ort_cache',
        'enable_dynamic_shapes': True,
    }),
    'CPUExecutionProvider'
]

# For now, use a pre-converted ONNX model or convert on the fly
# We'll use optimum to export to ONNX first
from optimum.exporters.onnx import main_export

onnx_path = Path("./tinyllama_onnx")
if not onnx_path.exists():
    print("Exporting to ONNX (first time only)...")
    main_export(
        model_id,
        output=onnx_path,
        task="text-generation",
        opset=14,
        device="cpu",
        dtype="fp32",  # FP16 requires CUDA
    )

# Find the ONNX model file
onnx_model = list(onnx_path.glob("*.onnx"))[0]
print(f"Using model: {onnx_model}")

session = ort.InferenceSession(str(onnx_model), providers=providers)
print(f"Providers: {session.get_providers()}")

print("Model loaded! Starting chat...")
messages = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    
    messages.append({"role": "user", "content": user_input})
    
    # Format for TinyLlama
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="np")
    
    # Simple generation loop
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    
    generated = input_ids.copy()
    max_new_tokens = 100
    
    for _ in range(max_new_tokens):
        ort_inputs = {
            "input_ids": generated.astype(np.int64),
            "attention_mask": np.ones_like(generated).astype(np.int64),
        }
        
        outputs = session.run(None, ort_inputs)
        logits = outputs[0]
        next_token = np.argmax(logits[0, -1, :])
        
        generated = np.concatenate([generated, [[next_token]]], axis=1)
        
        if next_token == tokenizer.eos_token_id:
            break
    
    # Decode only new tokens
    new_tokens = generated[0, input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    
    print(f"Assistant: {response}")
    messages.append({"role": "assistant", "content": response})