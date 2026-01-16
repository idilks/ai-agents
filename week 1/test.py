import sys
print("Python executable:", sys.executable, flush=True)
print("Working directory:", __file__, flush=True)

try:
    import torch
    print("torch imported successfully", flush=True)
    print("torch version:", torch.__version__, flush=True)
except Exception as e:
    print(f"torch import failed: {e}", flush=True)

try:
    with open('shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    print(f"shakespeare.txt loaded: {len(text)} chars", flush=True)
except Exception as e:
    print(f"file read failed: {e}", flush=True)
