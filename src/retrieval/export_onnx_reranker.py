"""Export the bge reranker to ONNX and quantize it to int8, once, for `--onnx-int8` runs.

    python -m src.retrieval.export_onnx_reranker

Writes RERANK_ONNX_DIR/fp32/model.onnx (about 2.2 GB) and RERANK_ONNX_DIR/model_int8.onnx (about 540 MB),
outside git. The export and the quantization run in separate processes: together they need more than 16 GB of RAM.
Needs requirements-rerank.txt.
"""

import subprocess
import sys

from src.retrieval.search import RERANK_MODELS, RERANK_ONNX_DIR, RERANK_ONNX_FILE

FP32 = RERANK_ONNX_DIR / "fp32" / "model.onnx"


def export() -> None:
    import torch
    from sentence_transformers import CrossEncoder

    model, revision = RERANK_MODELS["hybrid_bm25_rerank"]
    encoder = CrossEncoder(model, revision=revision, max_length=512, device="cpu", model_kwargs={"dtype": torch.float32})
    sample = encoder.tokenizer(["Hva dekker forsikringen?"], ["Forsikringen dekker skade på bilen."], return_tensors="pt")
    FP32.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        encoder.model.eval(), (sample["input_ids"], sample["attention_mask"]), str(FP32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False, external_data=True,
    )


def quantize() -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(FP32), str(RERANK_ONNX_DIR / RERANK_ONNX_FILE), weight_type=QuantType.QInt8)


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:] == ["quantize"]:
        quantize()
    else:
        if not FP32.exists():
            subprocess.run([sys.executable, "-m", "src.retrieval.export_onnx_reranker", "export"], check=True)
        subprocess.run([sys.executable, "-m", "src.retrieval.export_onnx_reranker", "quantize"], check=True)
        print(f"Wrote {RERANK_ONNX_DIR / RERANK_ONNX_FILE}")
