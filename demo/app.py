"""Gradio demo. Talks to the running API, so it shows exactly what production serves."""

import os

import gradio as gr
import httpx

API_URL = os.environ.get("API_URL", "http://localhost:8080")
EXAMPLE = (
    "أعلنت وزارة التعليم اليوم عن إطلاق برنامج جديد لتدريب المعلمين على استخدام التقنيات الحديثة في الفصول الدراسية. "
    "وقالت الوزارة إن البرنامج سيبدأ في سبتمبر المقبل ويشمل خمسة آلاف معلم في المرحلة الأولى. "
    "وأضافت أن الهدف هو تحسين جودة التعليم وتقليل الفجوة بين المدارس في المدن والمناطق الريفية."
)


def summarize(text: str) -> tuple[str, str]:
    try:
        r = httpx.post(f"{API_URL}/summarize", json={"text": text or ""}, timeout=90)
    except httpx.HTTPError:
        raise gr.Error(f"The API at {API_URL} is not reachable. Start it with docker compose up.") from None
    if r.status_code == 422:
        raise gr.Error("Please paste an Arabic article of at least 50 characters.")
    if r.status_code != 200:
        raise gr.Error(f"The API returned {r.status_code}. Check the model server.")
    body = r.json()
    note = f"{body['latency_ms']:.0f} ms, {body['completion_tokens']} tokens"
    return body["summary"], note + (", article was cut to fit" if body["truncated"] else "")


with gr.Blocks(title="Arabic News Summarizer") as app:
    gr.Markdown("# Arabic News Summarizer\nQwen2.5 fine-tuned on XL-Sum, served with vLLM.")
    article = gr.Textbox(label="Article", lines=12, rtl=True)
    button = gr.Button("Summarize", variant="primary")
    summary = gr.Textbox(label="Summary", lines=3, rtl=True)
    stats = gr.Markdown()
    gr.Examples([[EXAMPLE]], inputs=article)
    button.click(summarize, article, [summary, stats])

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860)
