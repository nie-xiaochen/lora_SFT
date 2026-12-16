"""Shared Qwen3 inference for evaluation and the demo."""
from pathlib import Path
import time

from .prompts import messages

DEFAULT_MODEL = "./models/Qwen3-8B"
DEFAULT_ADAPTER = "outputs/qwen3-8b-4epoch"


def load_model(model_path, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("4-bit inference requires an NVIDIA CUDA GPU")
    local = Path(model_path).is_dir()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, device_map="auto",
        quantization_config=quant, local_files_only=local,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def generate_summary(model, tokenizer, dialogue, topic, max_new_tokens=180):
    import torch

    input_ids = tokenizer.apply_chat_template(
        messages(dialogue, topic), tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt",
    ).to(model.get_input_embeddings().weight.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(
            input_ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    generated = ids[0, input_ids.shape[-1]:]
    return {
        "prediction": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "latency_seconds": round(latency, 6),
        "input_tokens": input_ids.shape[-1],
        "generated_tokens": len(generated),
    }
