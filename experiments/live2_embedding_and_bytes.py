"""Embedding-table budgets and byte-level tokenization for the live-course Q&A."""
from pathlib import Path
import json
from transformers import AutoTokenizer
from tokenizers.pre_tokenizers import ByteLevel

ROOT = Path(__file__).resolve().parents[1]
model_dir = ROOT / "sources/models/finetuning-workshop/smollm2-135m"
tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
backend = json.loads(tokenizer.backend_tokenizer.to_str())
vocab = tokenizer.get_vocab()
alphabet = ByteLevel.alphabet()
samples = []
for text in ["你", "龘", "Kalamang", "Qazmiv"]:
    encoded = text.encode("utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False)
    samples.append({
        "text": text,
        "codepoints": [f"U+{ord(c):04X}" for c in text],
        "utf8_decimal": list(encoded),
        "utf8_hex": [f"{x:02X}" for x in encoded],
        "token_ids": ids,
        "vocabulary_pieces": tokenizer.convert_ids_to_tokens(ids),
        "decoded_individually": [tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in ids],
        "decoded_together": tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        "character_count": len(text),
        "byte_count": len(encoded),
        "token_count": len(ids),
    })
budgets = []
vocab_size = 128256
for width in [768, 1536, 3072, 12288]:
    parameters = vocab_size * width
    budgets.append({
        "vocab_size": vocab_size,
        "embedding_width": width,
        "parameters": parameters,
        "float16_bytes": 2 * parameters,
        "float16_mib": 2 * parameters / 2**20,
        "float16_gib": 2 * parameters / 2**30,
    })
result = {
    "model": "HuggingFaceTB/SmolLM2-135M",
    "local_model": str(model_dir.relative_to(ROOT)),
    "tokenizer_class": tokenizer.__class__.__name__,
    "vocab_size": tokenizer.vocab_size,
    "pre_tokenizer": backend.get("pre_tokenizer"),
    "decoder": backend.get("decoder"),
    "bpe_byte_fallback_flag": backend["model"].get("byte_fallback"),
    "bytelevel_alphabet_size": len(alphabet),
    "bytelevel_alphabet_symbols_in_vocab": sum(c in vocab for c in alphabet),
    "samples": samples,
    "embedding_budgets": budgets,
    "budget_scope": "One input embedding table stored in float16; V=128256 is held fixed. Training activations, gradients, optimizer states and other layers are accounted for separately.",
    "experiment_scope": "Tokenizer only for the byte examples; no model inference or quality comparison is performed.",
}
destination = ROOT / "sources/notes/live2-embedding-and-bytes-results.json"
destination.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
