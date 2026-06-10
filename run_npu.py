# run_npu.py
from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer
import os

# Use TinyLlama - works reliably on NPU with static shapes
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading model to NPU...")
ov_config = {
    "CACHE_DIR": "./ov_cache",
    "PERFORMANCE_HINT": "LATENCY",
    "INFERENCE_PRECISION_HINT": "f16",
}

# Try loading pre-exported model first, else export
local_model_path = "./tinyllama-npu"
if os.path.exists(local_model_path):
    print("Loading pre-exported model...")
    model = OVModelForCausalLM.from_pretrained(
        local_model_path,
        device="NPU",
        ov_config=ov_config
    )
else:
    print("Exporting and compiling model for NPU (first time only)...")
    model = OVModelForCausalLM.from_pretrained(
        model_id,
        export=True,
        device="NPU",
        ov_config=ov_config,
    )
    # Save for future instant loads
    print("Saving exported model...")
    model.save_pretrained(local_model_path)

tokenizer = AutoTokenizer.from_pretrained(model_id if not os.path.exists(local_model_path) else local_model_path)

print("Model loaded! Starting chat...")
messages = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    
    messages.append({"role": "user", "content": user_input})
    
    # Format for TinyLlama
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    
    outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.7, do_sample=True)
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    
    print(f"Assistant: {response}")
    messages.append({"role": "assistant", "content": response})