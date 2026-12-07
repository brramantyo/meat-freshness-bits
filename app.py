"""
How many bits does a meat freshness classifier need?
Interactive demo for an information theory final project (Hutama Arif Bramantyo, Auburn University).

Upload a photo of unpackaged meat. The app treats it as a communication problem:
  source   = the 224x224 photo
  encoder  = JPEG on the phone (quality, resolution, color mode)
  receiver = a fresh/spoiled classifier on the server
and shows the bits sent and how much the receiver's decision changes.

Files next to this script:
  effb0_public_best.pth   classifier weights (trained on public data only)
  curve.csv               dataset results from the codec sweep (566 test images)
  examples/*.png          LOCBEEF test images (CC BY 4.0)
"""
import io
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import models, transforms  # noqa: E402

import labs  # noqa: E402  (hand-checkable labs, core in itcore.py)

HERE = Path(__file__).resolve().parent
CLASSES = ["fresh", "spoiled"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
QUALITIES = [5, 10, 20, 30, 50, 70, 80, 85, 90, 95]
RAW_BITS = 224 * 224 * 24
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e6e5e0"


# ------------------------------------------------------------------ model
def build_model():
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(nn.Linear(1280, 512), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(512, 2))
    return m


MODEL = build_model()
MODEL.load_state_dict(torch.load(HERE / "effb0_public_best.pth", map_location="cpu"))
MODEL.eval()
NORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
RESIZE = {s: transforms.Resize((s, s)) for s in (224, 112)}  # same resizing as the training/sweep code

CURVE = pd.read_csv(HERE / "curve.csv")
H_REF = float(CURVE["H_ref"].iloc[0])


@torch.no_grad()
def predict(images):
    return torch.softmax(MODEL(torch.stack([NORM(x) for x in images])), 1).numpy()


# ------------------------------------------------------------------ coding
def encode(img, q, chroma):
    buf = io.BytesIO()
    kw = dict(format="JPEG", quality=int(q), optimize=True)  # optimize: Huffman code fitted to this image
    if chroma == "4:4:4":
        kw["subsampling"] = 0
    img.save(buf, **kw)
    return buf.getvalue()


def png_bits(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return 8 * len(buf.getvalue())


def decode(b, size):
    dec = Image.open(io.BytesIO(b)).convert("RGB")
    return dec.resize((224, 224), Image.BICUBIC) if size != 224 else dec


def kl_bits(p, q, eps=1e-12):
    p, q = np.clip(p, eps, 1), np.clip(q, eps, 1)
    return float(np.sum(p * np.log2(p / q)))


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


# ------------------------------------------------------------------ plots
def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def kbit_axis(ax, lo=3.3, hi=80):
    ax.set_xscale("log")
    ticks = [t for t in [2, 3, 4, 6, 10, 15, 20, 30, 40, 60, 100, 150, 200, 300, 500] if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)


def plot_dataset(size, chroma, bits_now):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    for (ch, sz), g in CURVE.groupby(["chroma", "size"]):
        g = g.sort_values("mean_bits")
        mine = ch == chroma and sz == size
        c = BLUE if sz == 224 else ORANGE
        ax.plot(g.mean_bits / 1000, g.mi_bits, color=c, lw=2.4 if mine else 1.2, alpha=1 if mine else 0.35,
                ls="-" if ch == "4:2:0" else "--", marker="o", ms=4 if mine else 2, label=f"{sz} px, {ch}")
    ax.axhline(H_REF, color=MUTED, lw=1, ls=":")
    ax.text(78, H_REF + 0.015, "H(decision) = 0.999 bits", fontsize=8, color=MUTED, va="bottom", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    x_now = min(max(bits_now / 1000, 3.4), 78)
    ax.axvline(x_now, color=INK, lw=1, ls="-.")
    ax.text(x_now * 0.97, 0.05, "this photo", fontsize=8, color=INK, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    kbit_axis(ax)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Rate: bits sent per image (thousands, log scale)", color=INK)
    ax.set_ylabel("I(original decision; received decision)\n(bits)", color=INK)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout()
    return fig


def plot_this_image(rows, q_now):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    bits = np.array([r["bits"] for r in rows]) / 1000
    kl = np.array([r["kl"] for r in rows])
    same = np.array([r["same"] for r in rows])
    ax.plot(bits, kl, color=BLUE, lw=2, zorder=2)
    ax.scatter(bits[same], kl[same], s=34, color=BLUE, zorder=3, label="same decision")
    ax.scatter(bits[~same], kl[~same], s=40, marker="X", color=ORANGE, zorder=3, label="decision changed")
    for r, x, y in zip(rows, bits, kl):
        if r["q"] == q_now:
            ax.scatter([x], [y], s=140, facecolors="none", edgecolors=INK, lw=1.5, zorder=4)
            ax.annotate(f"q{q_now}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK)
    kbit_axis(ax, lo=bits.min() * 0.85, hi=bits.max() * 1.15)
    ax.set_xlabel("Rate: bits sent (thousands, log scale)", color=INK)
    ax.set_ylabel("Distortion: D(p ‖ q) in bits", color=INK)
    ax.set_ylim(bottom=0)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ main step
def fmt_bits(b):
    return f"{b:,.0f} bits ({b / 8 / 1024:.1f} KB)"


def run(img, q, size_label, chroma):
    if img is None:
        return (None, "Upload a photo or pick an example.", None, "", "", None, None, "")
    size = 224 if size_label.startswith("224") else 112
    img = img.convert("RGB")
    x_ref = RESIZE[224](img)
    base = RESIZE[size](img)
    b_png = png_bits(x_ref)

    # all qualities for this setting, so we can draw this photo's own rate-distortion points
    blobs = {qq: encode(base, qq, chroma) for qq in sorted(set(QUALITIES) | {int(q)})}
    decoded = {qq: decode(b, size) for qq, b in blobs.items()}
    P = predict([x_ref] + list(decoded.values()))
    p_ref = P[0]
    rows = []
    for k, qq in enumerate(decoded):
        p_q = P[k + 1]
        rows.append(dict(q=qq, bits=8 * len(blobs[qq]), p=p_q, kl=kl_bits(p_ref, p_q),
                         same=int(p_q.argmax()) == int(p_ref.argmax())))
    now = next(r for r in rows if r["q"] == int(q))
    x_now = decoded[int(q)]

    source_md = f"Raw **{RAW_BITS:,} bits** · PNG (lossless) {b_png:,} bits"
    enc_md = (f"Sent **{now['bits']:,} bits** · {RAW_BITS / now['bits']:.0f}× smaller than raw · "
              f"PSNR {psnr(x_ref, x_now):.1f} dB")
    d_ref, d_now = CLASSES[int(p_ref.argmax())], CLASSES[int(now["p"].argmax())]
    verdict = "✓ **Same decision**" if now["same"] else f"✗ **Decision changed:** {d_ref} → {d_now}"
    recv_md = (
        f"| | Decision | P(fresh) | P(spoiled) |\n|---|---|---|---|\n"
        f"| Original | **{d_ref}** | {p_ref[0]:.3f} | {p_ref[1]:.3f} |\n"
        f"| Received | **{d_now}** | {now['p'][0]:.3f} | {now['p'][1]:.3f} |\n\n"
        f"{verdict} · D(p ‖ q) = **{now['kl']:.4f} bits**"
    )
    sel = CURVE[(CURVE["size"] == size) & (CURVE["chroma"] == chroma) & (CURVE["q"] == int(q))]
    if len(sel):
        s = sel.iloc[0]
        data_md = (
            f"| 566 test images, this setting | |\n|---|---|\n"
            f"| Average bits sent | {s.mean_bits:,.0f} |\n"
            f"| Same decision | {s.agreement * 100:.1f}% |\n"
            f"| I(original; received) | {s.mi_bits:.3f} of {H_REF:.3f} bits |\n"
            f"| Flips fresh → spoiled / spoiled → fresh | {int(s.f2s)} / {int(s.s2f)} |\n"
            f"| Sending only the decision | ≤ 1 bit |"
        )
    else:
        data_md = "No dataset result for this quality."
    return (x_now, enc_md, x_ref, source_md, recv_md,
            plot_this_image(rows, int(q)), plot_dataset(size, chroma, now["bits"])) + (data_md,)


# ------------------------------------------------------------------ UI
INTRO = """
# How many bits does a meat freshness classifier need?
A phone sends a photo, a server decides **fresh** or **spoiled**. How few bits keep the same decision?
"""

FOOTER = """
*Information-theory core (quantizer, Huffman, entropy, relative entropy, mutual information): own code in `itcore.py`.
JPEG is a library baseline. Classifier trained on public photos of unpackaged meat; a research demo, not a food safety test.*
"""

CONCEPTS = """
| Concept | Formula | Where in the app |
|---|---|---|
| Entropy | H(X) = −Σ p(x) log₂ p(x) | Huffman lab, step 2 |
| Source coding theorem | H ≤ L < H + 1 | Huffman lab, step 5 |
| Kraft inequality | Σ 2^(−ℓ(x)) ≤ 1 | Huffman lab, step 5 |
| Relative entropy | D(p ‖ q) = Σ p(x) log₂ (p(x)/q(x)) | Your photo: distortion of the decision |
| Mutual information | I(Y; Ŷ) ≤ H(Y) = 0.999 bits | Your photo: dataset plot |
| Rate vs. distortion | bits sent against D(p ‖ q) | Your photo: both plots |
| Data processing inequality | Y → X → X₁₁₂ → Ŷ: I(Y; Ŷ) ≤ I(Y; X₁₁₂) | 112 px curve levels off |
"""

with gr.Blocks(title="How many bits does the classifier need?") as demo:
    gr.Markdown(INTRO)
    with gr.Tabs():
        # ---------------------------------------------------------- tab 1: photo
        with gr.Tab("1. Your photo"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="pil", label="Upload a meat photo", height=300)
                    ex_files = sorted(str(p) for p in (HERE / "examples").glob("*.png"))
                    if ex_files:
                        gr.Examples(ex_files, inputs=inp, label="Or pick an example (LOCBEEF, CC BY 4.0)")
                with gr.Column(scale=1):
                    gr.Markdown("### Phone: encoder")
                    q_in = gr.Slider(5, 95, value=50, step=5, label="JPEG quality")
                    size_in = gr.Radio(["224 px (full size)", "112 px (shrink first)"],
                                       value="224 px (full size)", label="Resolution")
                    chroma_in = gr.Radio(["4:2:0", "4:4:4"], value="4:2:0",
                                         label="Color (4:2:0 = standard JPEG)")
            
            with gr.Row():
                with gr.Column():
                    ref_img = gr.Image(label="Original", interactive=False, height=260)
                    ref_md = gr.Markdown()
                with gr.Column():
                    out_img = gr.Image(label="Received", interactive=False, height=260)
                    enc_md = gr.Markdown()
            gr.Markdown("### Server: decision")
            recv_md = gr.Markdown()
            gr.Markdown("### Bits vs. distortion")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**This photo**")
                    plot_img = gr.Plot(show_label=False)
                with gr.Column():
                    gr.Markdown("**566 test images**")
                    plot_data = gr.Plot(show_label=False)
            data_md = gr.Markdown()

        # ---------------------------------------------------------- tab 2: Huffman
        with gr.Tab("2. Huffman lab"):
            hf_mode = gr.Radio(["Real values (quantize first)", "Symbols (text or space-separated tokens)"],
                               value="Real values (quantize first)", label="Input type")
            with gr.Row():
                hf_text = gr.Textbox(value="0.12, -0.31, 0.05, 0.48, 0.02, -0.07, 0.26, 0.01, -0.52, 0.09",
                                     label="Input", lines=2)
                hf_step = gr.Number(value=0.25, label="Step Δ (real values only)")
            hf_btn = gr.Button("Build the code", variant="primary")
            gr.Examples([["Real values (quantize first)", "0.12, -0.31, 0.05, 0.48, 0.02, -0.07, 0.26, 0.01, -0.52, 0.09", 0.25],
                         ["Symbols (text or space-separated tokens)", "ABRACADABRA", 1.0],
                         ["Symbols (text or space-separated tokens)", "AAAA", 1.0]],
                        inputs=[hf_mode, hf_text, hf_step], label="Examples (last: one-symbol edge case)")
            hf_md = gr.Markdown()
            hf_btn.click(labs.huffman_lab, [hf_mode, hf_text, hf_step], hf_md)

        # ---------------------------------------------------------- tab 3: theory
        with gr.Tab("Theory"):
            gr.Markdown(CONCEPTS)
    gr.Markdown(FOOTER)

    ins = [inp, q_in, size_in, chroma_in]
    outs = [out_img, enc_md, ref_img, ref_md, recv_md, plot_img, plot_data, data_md]
    inp.change(run, ins, outs)
    q_in.release(run, ins, outs)
    size_in.change(run, ins, outs)
    chroma_in.change(run, ins, outs)

if __name__ == "__main__":
    demo.launch()
