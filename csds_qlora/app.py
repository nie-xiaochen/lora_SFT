"""Gradio demo for topic-focused customer-service summaries."""
import argparse

from .inference import DEFAULT_ADAPTER, DEFAULT_MODEL, generate_summary, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    import gradio as gr

    model, tokenizer = load_model(a.model, a.adapter)

    def predict(dialogue, topic):
        if not dialogue.strip() or not topic.strip():
            raise gr.Error("请输入客服对话和指定话题")
        return generate_summary(model, tokenizer, dialogue, topic)["prediction"]

    gr.Interface(
        fn=predict,
        inputs=[gr.Textbox(lines=14, label="客服对话"), gr.Textbox(label="指定话题")],
        outputs=gr.Textbox(lines=5, label="话题摘要"),
        title="Qwen3-8B + QLoRA 中文客服话题摘要",
    ).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
