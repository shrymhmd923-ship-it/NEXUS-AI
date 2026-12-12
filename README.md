# NEXUS AI V8 — LoRA / QLoRA starter

## Important
- This is a starter fine-tuning pipeline, not proof of improved model quality.
- Run training on a CUDA GPU (Google Colab GPU runtime is one option).
- Do not run QLoRA training on the user's 8 GB CPU-only Windows PC.
- The included dataset is intentionally small for a smoke test. Expand and review it before claiming production-quality fine-tuning.
- The adapter is not a standalone model and is not automatically integrated into the existing Ollama/FastAPI app.

## Files
- `data/train.jsonl`: training examples
- `data/validation.jsonl`: held-out validation examples
- `train_lora.py`: QLoRA training
- `evaluate_adapter.py`: generate test answers using the adapter
- `requirements-colab.txt`: pinned training dependencies

## Google Colab steps
1. Create a new notebook and select Runtime > Change runtime type > T4 GPU (if available).
2. Upload this folder to Colab or clone/copy its files into the notebook workspace.
3. Install dependencies:
   `!pip install -r requirements-colab.txt`
4. Confirm GPU:
   `!nvidia-smi`
5. Run training:
   `!python train_lora.py`
6. Evaluate:
   `!python evaluate_adapter.py`

The scripts expect the current working directory to contain `data/`, `outputs/`, and the Python scripts.

## Dataset format
Each JSONL line is one JSON object:
`{"instruction":"...","input":"","output":"..."}`

## Next integration stage
After evaluating and reviewing the adapter, choose an integration path:
- Load the adapter directly through Transformers/PEFT in a Python service; or
- Merge/export the adapter and convert the model to a format supported by Ollama.
Do not replace the existing NEXUS production model until the fine-tuned model has been evaluated.
