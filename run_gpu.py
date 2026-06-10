# run_gpu.py - Use Intel GPU (Arc) via OpenVINO - works reliably
from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer, TextIteratorStreamer
import os
import time
import threading

# MODEL OPTIONS - uncomment one:
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"          # Fast, 1.1B params
# model_id = "microsoft/Phi-3-mini-4k-instruct"           # Better quality, 3.8B (may need static shapes)
# model_id = "microsoft/Phi-3.5-mini-instruct"            # Better quality, 3.8B
# model_id = "google/gemma-2-2b-it"                       # Good balance, 2B
# model_id = "meta-llama/Llama-3.2-1B-Instruct"           # Fast, 1B (needs HF token)
# model_id = "Qwen/Qwen2.5-1.5B-Instruct"                 # Strong, 1.5B

local_model_path = f"./{model_id.split('/')[-1].lower()}-gpu"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

print("Loading model to Intel GPU...")
ov_config = {
    "CACHE_DIR": "./ov_cache",
    "PERFORMANCE_HINT": "LATENCY",
    "INFERENCE_PRECISION_HINT": "f16",
}

if os.path.exists(local_model_path):
    print("Loading pre-exported model...")
    model = OVModelForCausalLM.from_pretrained(
        local_model_path,
        device="GPU",
        ov_config=ov_config
    )
else:
    print("Exporting and compiling model for GPU (first time only)...")
    model = OVModelForCausalLM.from_pretrained(
        model_id,
        export=True,
        device="GPU",
        ov_config=ov_config,
    )
    print("Saving exported model...")
    model.save_pretrained(local_model_path)
    tokenizer.save_pretrained(local_model_path)

print("Model loaded! Starting chat...")
messages = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    
    messages.append({"role": "user", "content": user_input})
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    input_tokens = inputs.input_ids.shape[-1]
    
    # Setup streaming
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generation_kwargs = {
        **inputs,
        "max_new_tokens": 200,
        "temperature": 0.7,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
        "streamer": streamer,
    }
    
    start_time = time.time()
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    print("Assistant: ", end="", flush=True)
    generated_text = ""
    token_count = 0
    
    for new_text in streamer:
        print(new_text, end="", flush=True)
        generated_text += new_text
        token_count += len(tokenizer.encode(new_text, add_special_tokens=False))
    
    thread.join()
    end_time = time.time()
    
    total_time = end_time - start_time
    tokens_per_sec = token_count / total_time if total_time > 0 else 0
    
    print(f"\n  [Tokens: {token_count} generated | {total_time:.2f}s | {tokens_per_sec:.1f} tok/s | Input: {input_tokens}]")
    
    messages.append({"role": "assistant", "content": generated_text.strip()})