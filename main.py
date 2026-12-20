"""Mental Health Support Assistant: FastAPI API + Gradio UI + LangSmith Tracing + Tiktoken.

Run:  uvicorn main:app --reload
API docs: http://127.0.0.1:8000/docs      UI: http://127.0.0.1:8000/ui
"""
import os
import time
import tiktoken
import gradio as gr
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

PORT = int(os.getenv("PORT", "8000"))

# Initialize LLM via OpenRouter
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "openai/gpt-4o-mini"),
    temperature=0.7,
    max_tokens=500,
    api_key=os.getenv("OPENROUTER_API_KEY", ""),
    base_url="https://openrouter.ai/api/v1",
)

# Initialize tokenizer for token counting
try:
    tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")
except Exception:
    tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a given text using tiktoken."""
    return len(tokenizer.encode(text))


# ---------------- FastAPI ----------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000, examples=["I am feeling overwhelmed with work today."])


api = FastAPI(title="Mental Health Support Assistant", description="LLMOps project with FastAPI, LangSmith, and Tiktoken")


@api.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/ui")


@api.get("/health")
def health():
    return {"status": "ok", "service": "mental-health-chatbot"}


@api.post("/chat")
def chat(request: ChatRequest):
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(500, "OPENROUTER_API_KEY is not set")

    start_time = time.time()
    system_prompt = (
        "You are a compassionate, empathetic mental health support virtual assistant. "
        "Provide supportive, gentle, and non-judgmental guidance. "
        "Always encourage professional help if the user expresses severe distress."
    )

    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=request.message)
        ]

        # Token counts
        input_tokens = count_tokens(system_prompt + " " + request.message)

        response = llm.invoke(messages)

        output_tokens = count_tokens(response.content)
        total_tokens = input_tokens + output_tokens
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "response": response.content,
            "metrics": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "latency_ms": latency_ms
            }
        }
    except Exception as exc:
        raise HTTPException(502, f"Model generation failed: {exc}")


# ---------------- Gradio UI ----------------
def ui_chat(user_message: str, history: list):
    if not user_message.strip():
        raise gr.Error("Please enter a message.")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise gr.Error("OPENROUTER_API_KEY is not set")

    start_time = time.time()
    system_prompt = (
        "You are a compassionate, empathetic mental health support virtual assistant. "
        "Provide supportive, gentle, and non-judgmental guidance. "
        "Always encourage professional help if the user expresses severe distress."
    )
    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ]
        input_tokens = count_tokens(system_prompt + " " + user_message)

        res = llm.invoke(messages)

        output_tokens = count_tokens(res.content)
        total_tokens = input_tokens + output_tokens
        latency_ms = round((time.time() - start_time) * 1000, 2)

        # Separate lines for metrics
        metrics_display = (
            f"**Latency:** {latency_ms} ms<br>"
            f"**Input Tokens:** {input_tokens}<br>"
            f"**Output Tokens:** {output_tokens}<br>"
            f"**Total Tokens:** {total_tokens}"
        )

        # Update conversation history
        new_history = history + [(user_message, res.content)]

        # Build history HTML
        history_html = ""
        for u, b in new_history:
            history_html += (
                '<div style="margin-bottom:12px;padding:14px;background:#f0fdfa;'
                'border-radius:10px;border-left:4px solid #10b981;">'
                '<div style="font-size:0.78rem;color:#047857;font-weight:700;'
                'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:5px;">You</div>'
                f'<div style="color:#1f2937;margin-bottom:8px;">{u}</div>'
                '<div style="font-size:0.78rem;color:#047857;font-weight:700;'
                'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:5px;">Assistant</div>'
                f'<div style="color:#1f2937;line-height:1.5;">{b}</div>'
                '</div>'
            )
        if not history_html:
            history_html = "<div style='color:#6b7280;font-style:italic;text-align:center;padding:20px;'>No conversation history yet.</div>"

        return res.content, metrics_display, new_history, history_html
    except Exception as exc:
        raise gr.Error(str(exc))


def clear_all():
    """Clear message, output, metrics, history state, and history display."""
    return (
        "",
        "*Supportive guidance will appear here.*",
        "*Metrics will appear here after response.*",
        [],
        "*No conversation history yet.*",
    )


THEME = gr.themes.Soft(
    primary_hue="emerald", neutral_hue="slate",
)
CSS = """
.gradio-container {max-width: 900px !important; margin: auto;}
#hero {background: linear-gradient(135deg, #065f46 0%, #047857 100%);
       border-radius: 20px; padding: 32px; color: #fff; margin-bottom: 20px;}
#hero h1 {color: #fff; font-size: 2.2rem; font-weight: 800; margin: 0 0 8px;}
#hero p {color: #d1fae5; font-size: 1rem; margin: 0;}
"""

with gr.Blocks(title="Mental Health Support Assistant") as demo:
    history_state = gr.State([])

    gr.HTML("<div id='hero'><h1>Mental Health Support Assistant</h1>"
            "<p>A safe, compassionate space to share how you're feeling and receive supportive guidance.</p></div>")

    with gr.Row():
        with gr.Column(scale=2):
            msg = gr.Textbox(label="How are you feeling today?", placeholder="Type your thoughts here...", lines=3)
            with gr.Row():
                btn = gr.Button("Get Support", variant="primary", scale=2)
                clear = gr.Button("Clear", scale=1)
            metrics_box = gr.Markdown("*Metrics will appear here after response.*")
        with gr.Column(scale=3):
            output = gr.Markdown(value="*Supportive guidance will appear here.*")

    with gr.Accordion("View Conversation History", open=False):
        history_display = gr.HTML(value="*No conversation history yet.*")

    btn.click(
        ui_chat,
        [msg, history_state],
        [output, metrics_box, history_state, history_display],
    )
    msg.submit(
        ui_chat,
        [msg, history_state],
        [output, metrics_box, history_state, history_display],
    )
    clear.click(
        clear_all,
        None,
        [msg, output, metrics_box, history_state, history_display],
    )

# Mount Gradio app onto FastAPI
app = gr.mount_gradio_app(api, demo, path="/ui", theme=THEME, css=CSS)
