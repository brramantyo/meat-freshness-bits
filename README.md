# How many bits does a meat freshness classifier need?

Interactive web app for an Information Theory final project (Hutama Arif Bramantyo, Auburn University, Fall 2026).

A phone takes a photo of meat and a server decides if it is fresh or spoiled. The app treats this as a
communication problem and asks how few bits the phone can send so the server still reaches the same decision.

## What the app does

| Tab | What the user does | Information theory |
|---|---|---|
| 1. Your photo | Upload a photo, compress it, see bits sent and the classifier's decision | Rate, relative entropy, mutual information, data processing inequality (JPEG is a library baseline) |
| 2. Huffman lab | Enter real values and a step size, or symbols | Uniform quantizer, Huffman code, Kraft inequality, H <= L < H + 1 |

The information-theory core is our own code in `itcore.py` (quantizer, Huffman code with encoder and decoder,
entropy, relative entropy, mutual information). No compression library is used for it.

## Live URL

No public URL. Hugging Face now requires a paid plan for Gradio Spaces, so the app runs locally,
as the project guide allows.

## Run locally

1. Get the code. Either clone it:

   ```
   git clone https://github.com/brramantyo/meat-freshness-bits
   cd meat-freshness-bits
   ```

   or click **Code → Download ZIP** on this page, unzip it, and open a terminal in that folder.

2. Install the dependencies and start the app:

   ```
   pip install -r requirements.txt
   python app.py
   ```

3. Open http://127.0.0.1:7860 in a browser.

Requires Python 3.10 or newer (tested on Windows 11 with Python 3.14). Installing PyTorch takes a few
minutes, and the first start takes about a minute while the model loads.

## Run the tests

```
python -m pytest -q
```
`tests/test_itcore.py` checks the core against hand-computed results, including the trial example from the report.

## Files

- `app.py`: user interface (Gradio) and the photo tab
- `itcore.py`: information-theory core
- `labs.py`: Huffman lab
- `curve.csv`: codec sweep results on 566 test images
- `tests/`: tests
- `examples/`: LOCBEEF test images (T. M. Dharma, R. Adriman and K. Saddami, Mendeley Data, 2022,
  doi:10.17632/7b67ynzr6k.1, CC BY 4.0), resized to 224 x 224

This is a research demo, not a food safety test.
