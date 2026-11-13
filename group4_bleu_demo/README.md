# Group 4 — BLEU Score Live Demo

## Run on your Mac or Windows PC

1. Open this folder in VS Code or Terminal.
2. Create and activate a Python environment (recommended):

   **Mac / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows PowerShell**
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install the UI package:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Launch the demonstration:
   ```bash
   python -m streamlit run app.py
   ```
5. Open the local address printed in Terminal (usually http://localhost:8501).

No GPU, API key, external LLM, or internet connection is required **after installing dependencies**.

## Quick fallback if you cannot install Streamlit

```bash
python3 bleu_core.py
```