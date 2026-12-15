import argparse
from prompts import messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter", default="outputs/qlora")
    a = p.parse_args()
    import torch
    import gradio as gr
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available():
        raise SystemExit("The demo requires a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, device_map="auto", torch_dtype=dtype,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype))
    model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    def predict(dialogue, topic):
        inputs = tokenizer.apply_chat_template(
            messages(dialogue, topic), tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(inputs, do_sample=False, max_new_tokens=180,
                                 pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0, inputs.shape[-1]:], skip_special_tokens=True).strip()

    gr.Interface(fn=predict,
                 inputs=[gr.Textbox(lines=14, label="客服对话"), gr.Textbox(label="指定话题")],
                 outputs=gr.Textbox(lines=5, label="工单摘要"),
                 title="基于 Qwen3 + QLoRA 的 CSDS-topic 客服摘要").launch(server_name="0.0.0.0")


if __name__ == "__main__":
    main()
