"""
Gradio demo for Neuralese (Hugging Face Spaces).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces

    HAS_ZEROGPU = True
except ImportError:
    HAS_ZEROGPU = False

    class _DummySpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def decorator(fn):
                return fn

            return decorator

    spaces = _DummySpaces()

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LOW_MEM = os.environ.get("NEURALESE_LOW_MEM", "0") == "1"
MODEL_ID = os.environ.get("NEURALESE_MODEL_ID", DEFAULT_MODEL_ID)


@dataclass
class PacketInfo:
    step: int
    top_tokens: List[Tuple[str, int, float]]
    vector: List[float]


@dataclass
class TransmissionResult:
    decoded_output: str
    transmitted_shape: Tuple[int, ...]
    top_k: Optional[int]
    temperature: float
    num_packets: int
    packets: List[PacketInfo] = field(default_factory=list)


def _detect_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def _load_causal_lm(model_id: str, dtype: torch.dtype, device: torch.device):
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    return model.to(device).eval()


class NeuraleseChannel:
    """Connects two separate LLM instances (Agent A to Agent B) via raw vectors."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        independent_instances: bool = True,
        preload_cpu: bool = False,
    ) -> None:
        self.model_id = model_id
        if preload_cpu:
            self.device = torch.device("cpu")
            self.dtype = torch.bfloat16
        else:
            self.device, self.dtype = _detect_device_and_dtype()
        self.independent_instances = independent_instances

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.agent_a = _load_causal_lm(model_id, self.dtype, self.device)
        self.agent_b = (
            _load_causal_lm(model_id, self.dtype, self.device)
            if independent_instances
            else self.agent_a
        )

    def ensure_device(self) -> None:
        target_device, target_dtype = _detect_device_and_dtype()
        if self.device != target_device or self.dtype != target_dtype:
            self.device = target_device
            self.dtype = target_dtype
            self.agent_a.to(device=target_device, dtype=target_dtype)
            if self.independent_instances:
                self.agent_b.to(device=target_device, dtype=target_dtype)

    def _blend_vector(
        self,
        logits: torch.Tensor,
        embed_matrix: torch.Tensor,
        top_k: Optional[int],
        temperature: float,
        step_idx: int,
    ) -> Tuple[torch.Tensor, PacketInfo]:
        vocab_size = logits.shape[-1]
        scaled_logits = logits.float() / max(temperature, 1e-4)

        use_full_vocab = top_k is None or top_k <= 0 or top_k >= vocab_size
        if use_full_vocab:
            probs = torch.softmax(scaled_logits, dim=-1)
            soft_vec_f32 = torch.matmul(probs, embed_matrix.float()).unsqueeze(1)
            disp_k = min(5, vocab_size)
            disp_probs, disp_idx = torch.topk(probs, k=disp_k, dim=-1)
        else:
            k = min(int(top_k), vocab_size)
            top_vals, top_idx = torch.topk(scaled_logits, k=k, dim=-1)
            top_probs = torch.softmax(top_vals, dim=-1)
            top_embeds = embed_matrix[top_idx].float()
            soft_vec_f32 = torch.sum(
                top_probs.unsqueeze(-1) * top_embeds, dim=1, keepdim=True
            )
            disp_k = min(5, k)
            disp_probs = top_probs[:, :disp_k]
            disp_idx = top_idx[:, :disp_k]

        top_tokens = [
            (
                self.tokenizer.decode([int(disp_idx[0, i].item())]),
                int(disp_idx[0, i].item()),
                float(disp_probs[0, i].item()),
            )
            for i in range(disp_k)
        ]
        full_vec = [round(float(x), 6) for x in soft_vec_f32[0, 0].tolist()]
        info = PacketInfo(step=step_idx, top_tokens=top_tokens, vector=full_vec)
        return soft_vec_f32.to(dtype=embed_matrix.dtype), info

    @torch.no_grad()
    def transmit(
        self,
        message: str,
        agent_b_prompt: str,
        num_packets: int = 0,
        top_k: Optional[int] = 3,
        temperature: float = 0.7,
    ) -> TransmissionResult:
        self.ensure_device()
        if num_packets <= 0:
            tok_len = len(self.tokenizer.encode(message, add_special_tokens=False))
            num_packets = min(max(tok_len + 1, 4), 32)

        sender_prompt = (
            f"Memorize this message: {message}.\n"
            f"Output ONLY the message right now:"
        )
        receiver_prefix = "Agent A sent this message: "
        prompt_clean = agent_b_prompt.strip()
        receiver_suffix = (
            f"\n{prompt_clean}"
            if prompt_clean.endswith(":")
            else f"\n{prompt_clean}\nAnswer:"
        )

        a_ids = self.tokenizer(sender_prompt, return_tensors="pt").input_ids.to(self.device)
        a_embed_layer = self.agent_a.get_input_embeddings()
        a_embed_matrix = a_embed_layer.weight
        current_embeds = a_embed_layer(a_ids)

        vectors: List[torch.Tensor] = []
        packet_infos: List[PacketInfo] = []
        past_key_values = None

        for step in range(num_packets):
            outputs = self.agent_a(
                inputs_embeds=current_embeds,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            soft_vector, info = self._blend_vector(
                logits=logits,
                embed_matrix=a_embed_matrix,
                top_k=top_k,
                temperature=temperature,
                step_idx=step,
            )
            vectors.append(soft_vector)
            packet_infos.append(info)
            current_embeds = soft_vector

        transmitted_tensor = torch.cat(vectors, dim=1)

        b_embed_layer = self.agent_b.get_input_embeddings()
        prefix_ids = self.tokenizer(receiver_prefix, return_tensors="pt").input_ids.to(self.device)
        suffix_ids = self.tokenizer(receiver_suffix, return_tensors="pt").input_ids.to(self.device)

        b_input_embeds = torch.cat(
            [
                b_embed_layer(prefix_ids),
                transmitted_tensor.to(device=self.device, dtype=b_embed_layer.weight.dtype),
                b_embed_layer(suffix_ids),
            ],
            dim=1,
        )
        attention_mask = torch.ones(
            b_input_embeds.shape[:2], dtype=torch.long, device=self.device
        )

        b_output_ids = self.agent_b.generate(
            inputs_embeds=b_input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=num_packets + 24,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        decoded = self.tokenizer.decode(b_output_ids[0], skip_special_tokens=True).strip()

        return TransmissionResult(
            decoded_output=decoded,
            transmitted_shape=tuple(transmitted_tensor.shape),
            top_k=top_k,
            temperature=temperature,
            num_packets=num_packets,
            packets=packet_infos,
        )


_CHANNEL: Optional[NeuraleseChannel] = (
    NeuraleseChannel(
        model_id=MODEL_ID,
        independent_instances=not LOW_MEM,
        preload_cpu=True,
    )
    if HAS_ZEROGPU
    else None
)


def get_channel() -> NeuraleseChannel:
    global _CHANNEL
    if _CHANNEL is None:
        _CHANNEL = NeuraleseChannel(
            model_id=MODEL_ID,
            independent_instances=not LOW_MEM,
        )
    return _CHANNEL


def _clean_tok(tok: str) -> str:
    return repr(tok).strip("'")


def _format_wire_preview(result: TransmissionResult) -> str:
    hidden_dim = result.transmitted_shape[-1]
    lines = [
        f"Sent {result.num_packets} lists of {hidden_dim} numbers (0 words of text):"
    ]
    for p in result.packets[:3]:
        nums = ", ".join(f"{n:+.3f}" for n in p.vector[:6])
        lines.append(f"Step {p.step + 1}: [{nums}, ...]")
    if len(result.packets) > 3:
        lines.append(f"... ({len(result.packets) - 3} more)")
    return "\n".join(lines)


def _save_numbers_json(result: TransmissionResult) -> str:
    payload = {
        "model": MODEL_ID,
        "num_steps": result.num_packets,
        "numbers_per_step": result.transmitted_shape[-1],
        "top_k": result.top_k,
        "temperature": result.temperature,
        "agent_b_output": result.decoded_output,
        "steps": [
            {
                "step": p.step + 1,
                "top_words": [
                    {"text": tok, "weight": round(prob, 4)}
                    for tok, _, prob in p.top_tokens[:3]
                ],
                "numbers": p.vector,
            }
            for p in result.packets
        ],
    }
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=tempfile.gettempdir(),
        prefix="neuralese_numbers_",
        suffix=".json",
        delete=False,
    )
    json.dump(payload, tmp, indent=2)
    tmp.close()
    return tmp.name


def _build_packets_table(result: TransmissionResult) -> List[List[str]]:
    rows = []
    for p in result.packets:
        blend = "  +  ".join(
            f"{prob * 100:.0f}% `{_clean_tok(tok)}`" for tok, _, prob in p.top_tokens[:3]
        )
        rows.append([f"Step {p.step + 1}", blend])
    return rows


def _plot_neuralese(result: TransmissionResult):
    """Show the top-3 word pieces mixed into each step, styled for veerbajaj.com."""
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=120)
    fig.patch.set_facecolor("#151b2d")
    ax.set_facecolor("#151b2d")
    steps = [p.step + 1 for p in result.packets]

    p1 = [p.top_tokens[0][2] * 100 if len(p.top_tokens) > 0 else 0.0 for p in result.packets]
    p2 = [p.top_tokens[1][2] * 100 if len(p.top_tokens) > 1 else 0.0 for p in result.packets]
    p3 = [p.top_tokens[2][2] * 100 if len(p.top_tokens) > 2 else 0.0 for p in result.packets]

    ax.bar(steps, p1, label="1st choice", color="#45e180", edgecolor="none")
    ax.bar(steps, p2, bottom=p1, label="2nd choice", color="#00bf63", edgecolor="none")
    ax.bar(
        steps,
        p3,
        bottom=[a + b for a, b in zip(p1, p2)],
        label="3rd choice",
        color="#2e3447",
        edgecolor="none",
    )

    for step, pkt, h1 in zip(steps, result.packets, p1):
        if pkt.top_tokens:
            label = _clean_tok(pkt.top_tokens[0][0])[:10]
            ax.text(
                step,
                min(h1 / 2, 48),
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="#052110" if h1 > 22 else "#dce1fb",
                fontweight="bold",
                rotation=90 if len(steps) > 10 else 0,
            )

    ax.set_ylim(0, 105)
    ax.set_xticks(steps)
    ax.set_xlabel("Step (Agent A to Agent B)", color="#bbcbbb", fontsize=9)
    ax.set_ylabel("Mix Share (%)", color="#bbcbbb", fontsize=9)
    ax.set_title("Word Pieces Mixed Into Each Number List", color="#dce1fb", fontsize=11, pad=10)
    ax.tick_params(colors="#bbcbbb", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(loc="lower right", frameon=False, labelcolor="#bbcbbb")
    ax.grid(axis="y", color="#dce1fb", alpha=0.08)
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


@spaces.GPU(duration=30)
def run_neuralese(
    message: str,
    agent_b_prompt: str,
    mode: str,
    top_k: int,
    temperature: float,
    num_steps: int,
):
    message = (message or "").strip()
    agent_b_prompt = (agent_b_prompt or "").strip() or "Repeat the exact message back to me:"
    if not message:
        return "Enter a message first.", "", gr.update(value=None, interactive=False), None, []

    channel = get_channel()
    if mode == "1 word (normal text)":
        effective_top_k: Optional[int] = 1
    elif mode == "All 151,936 words (noisy)":
        effective_top_k = None
    else:
        effective_top_k = int(top_k)

    res = channel.transmit(
        message=message,
        agent_b_prompt=agent_b_prompt,
        num_packets=int(num_steps),
        top_k=effective_top_k,
        temperature=float(temperature),
    )

    json_path = _save_numbers_json(res)
    return (
        res.decoded_output,
        _format_wire_preview(res),
        gr.update(value=json_path, interactive=True),
        _plot_neuralese(res),
        _build_packets_table(res),
    )


HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
"""

CUSTOM_CSS = """
:root, .dark {
    --body-background-fill: #0c1324 !important;
    --background-fill-primary: #151b2d !important;
    --background-fill-secondary: #0c1324 !important;
    --block-background-fill: #151b2d !important;
    --block-border-width: 0px !important;
    --block-shadow: none !important;
    --block-radius: 14px !important;
    --block-label-background-fill: transparent !important;
    --block-label-border-width: 0px !important;
    --block-label-text-color: #dce1fb !important;
    --block-title-text-color: #dce1fb !important;
    --panel-background-fill: #151b2d !important;
    --panel-border-width: 0px !important;
    --input-background-fill: #2e3447 !important;
    --input-background-fill-focus: #343b52 !important;
    --input-border-width: 0px !important;
    --input-shadow-focus: 0 0 0 2px rgba(69, 225, 128, 0.30) !important;
    --body-text-color: #bbcbbb !important;
    --body-text-color-subdued: #8f9f94 !important;
    --color-accent: #45e180 !important;
    --border-color-primary: rgba(187, 203, 187, 0.12) !important;
    --table-even-background-fill: #151b2d !important;
    --table-odd-background-fill: #1c2337 !important;
    --table-row-focus: #23293c !important;
    --table-border-color: transparent !important;
    --table-radius: 12px !important;
    --neutral-950: #0c1324 !important;
    --neutral-900: #151b2d !important;
    --neutral-800: #1c2337 !important;
    --neutral-700: #23293c !important;
    --neutral-600: #2e3447 !important;
    --font: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

body, .gradio-container {
    background: #0c1324 !important;
    color: #bbcbbb !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    max-width: 1080px !important;
    padding: 40px 28px 64px !important;
}

.hero-block {
    padding: 0 64px 20px 8px !important;
    background: transparent !important;
    box-shadow: none !important;
}

.hero-block h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 2.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.035em !important;
    color: #dce1fb !important;
    margin-bottom: 0.45rem !important;
    line-height: 1.1 !important;
}

.hero-block p {
    color: #bbcbbb !important;
    font-size: 1.02rem !important;
    line-height: 1.55 !important;
    max-width: 580px !important;
}

.surface-panel {
    background: #151b2d !important;
    border-radius: 16px !important;
    padding: 24px !important;
    border: none !important;
    gap: 16px !important;
}

.luminous-tray {
    background: #23293c !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: inset 0 1px 0 rgba(69, 225, 128, 0.28), inset 0 22px 40px -22px rgba(69, 225, 128, 0.16) !important;
}

.luminous-tray textarea {
    background: transparent !important;
    color: #dce1fb !important;
    font-size: 1.05rem !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    padding: 4px 0 !important;
}

.wire-box textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 0.85rem !important;
    color: #bbcbbb !important;
}

button.primary {
    background: linear-gradient(135deg, #45e180, #00bf63) !important;
    color: #052110 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.98rem !important;
    padding: 12px 20px !important;
    border: none !important;
    border-radius: 0.75rem !important;
    box-shadow: 0 16px 36px rgba(0, 191, 99, 0.18) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 20px 42px rgba(0, 191, 99, 0.28) !important;
}

button.secondary, .download-btn {
    background: rgba(35, 41, 60, 0.65) !important;
    border: 1px solid rgba(187, 203, 187, 0.18) !important;
    color: #45e180 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    border-radius: 0.75rem !important;
    transition: background 0.15s ease, border-color 0.15s ease !important;
}

button.secondary:hover, .download-btn:hover {
    background: #23293c !important;
    border-color: rgba(69, 225, 128, 0.45) !important;
}

textarea, input[type="text"] {
    background: #2e3447 !important;
    color: #dce1fb !important;
    border: none !important;
    border-radius: 10px !important;
}

textarea:focus, input[type="text"]:focus {
    background: #343b52 !important;
    box-shadow: 0 0 0 2px rgba(69, 225, 128, 0.30) !important;
    outline: none !important;
}

.accordion {
    background: #1c2337 !important;
    border: none !important;
    border-radius: 12px !important;
}

/* Remove muddy black backgrounds from Examples & Dataframe tables */
table, .table-wrap, .gallery, .samples-table, .dataframe {
    background: transparent !important;
    border: none !important;
    border-radius: 12px !important;
}

table {
    border-collapse: separate !important;
    border-spacing: 0 6px !important;
}

table thead th {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    color: #8f9f94 !important;
    background: transparent !important;
    border: none !important;
    padding: 6px 12px !important;
}

table tbody tr {
    background: #1c2337 !important;
    border: none !important;
    transition: background 0.15s ease !important;
}

table tbody tr:nth-child(even) {
    background: #23293c !important;
}

table tbody tr:hover {
    background: #2e3447 !important;
}

table tbody td {
    color: #dce1fb !important;
    border: none !important;
    padding: 10px 12px !important;
    font-size: 0.88rem !important;
}

table tbody td:first-child {
    border-radius: 10px 0 0 10px !important;
}

table tbody td:last-child {
    border-radius: 0 10px 10px 0 !important;
}

/* Clean up floating label pills on Plot & Dataframe */
.block label > span, .block > .label-wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #dce1fb !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
}

footer {
    opacity: 0.4 !important;
}
"""

with gr.Blocks(title="Neuralese Demo") as demo:
    gr.Markdown(
        """
        # Neuralese Demo
        Agent A sends a message to Agent B using raw lists of numbers instead of words. No text is sent between them. [Read the blog post](https://blog.veerbajaj.com/blog/neuralese).
        """,
        elem_classes=["hero-block"],
    )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes=["surface-panel"]):
            msg_in = gr.Textbox(
                label="Message for Agent A to send",
                value="ARTIFICIAL INTELLIGENCE RESEARCH",
                lines=2,
            )
            prompt_in = gr.Textbox(
                label="Prompt for Agent B",
                value="Repeat the exact message back to me:",
                lines=1,
            )
            run_btn = gr.Button("Send Without Words", variant="primary")
            gr.Examples(
                examples=[
                    [
                        "ARTIFICIAL INTELLIGENCE RESEARCH",
                        "Repeat the exact message back to me:",
                    ],
                    [
                        "THE OWL FLIES AT MIDNIGHT",
                        "Repeat the exact message back to me:",
                    ],
                    [
                        "Satellite Vega-7 launches Thursday at 04:00 UTC due to high winds.",
                        "When is Satellite Vega-7 launching?",
                    ],
                ],
                inputs=[msg_in, prompt_in],
            )
            with gr.Accordion("Settings", open=False):
                mode_in = gr.Radio(
                    label="Mode",
                    choices=[
                        "Neuralese (mix top words)",
                        "1 word (normal text)",
                        "All 151,936 words (noisy)",
                    ],
                    value="Neuralese (mix top words)",
                )
                k_slider = gr.Slider(
                    minimum=2,
                    maximum=50,
                    value=3,
                    step=1,
                    label="Words to mix (Top-k)",
                )
                temp_slider = gr.Slider(
                    minimum=0.1,
                    maximum=2.0,
                    value=0.7,
                    step=0.05,
                    label="Mix strength (Temperature)",
                )
                steps_slider = gr.Slider(
                    minimum=0,
                    maximum=32,
                    value=0,
                    step=1,
                    label="Number of steps (0 = auto)",
                )

        with gr.Column(scale=1, elem_classes=["surface-panel"]):
            decoded_out = gr.Textbox(
                label="Agent B output",
                lines=3,
                interactive=False,
                elem_classes=["luminous-tray"],
            )
            wire_out = gr.Textbox(
                label="What actually passed between Agent A and Agent B",
                lines=6,
                interactive=False,
                elem_classes=["wire-box"],
            )
            download_out = gr.DownloadButton(
                label="Download all sent numbers (.json)",
                variant="secondary",
                interactive=False,
                elem_classes=["download-btn"],
            )

    with gr.Column(elem_classes=["surface-panel"]):
        packet_plot = gr.Plot(label="What was mixed into each step")
        packets_table = gr.Dataframe(
            headers=["Step", "Words mixed together"],
            interactive=False,
        )

    run_btn.click(
        fn=run_neuralese,
        inputs=[msg_in, prompt_in, mode_in, k_slider, temp_slider, steps_slider],
        outputs=[decoded_out, wire_out, download_out, packet_plot, packets_table],
    )


if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS, head=HEAD_HTML)
