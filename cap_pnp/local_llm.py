"""Offline Hugging Face generation worker. This process never imports robot control code."""
import json
import sys


def generate(request):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(8)
    source = request["model"]
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=dtype).to(device).eval()
    messages = [{"role": "system", "content": request["system"]},
                {"role": "user", "content": request["instruction"]}]
    inputs = tok.apply_chat_template(messages, tokenize=True, return_tensors="pt", return_dict=True,
                                     add_generation_prompt=True, enable_thinking=False).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=160, pad_token_id=tok.eos_token_id)
    tokens = output[0, inputs.input_ids.shape[1]:]
    return dict(text=tok.decode(tokens, skip_special_tokens=True), device=device,
                revision=getattr(model.config, "_commit_hash", None))


if __name__ == "__main__":
    print(json.dumps(generate(json.load(sys.stdin))))
