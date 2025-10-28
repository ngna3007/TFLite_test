"""
Convert PhoBERT to TensorFlow.js Format
========================================

This script converts the PhoBERT model from Hugging Face to TensorFlow.js format
for use in React Native with @tensorflow/tfjs-react-native.

TensorFlow.js will be slower than TFLite (3-5x) but works without native builds.
"""

import os
import json
import shutil
from pathlib import Path
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForMaskedLM
import tensorflowjs as tfjs

# Paths
OUTPUT_DIR = Path(__file__).parent / "output_tfjs"
ASSETS_DIR = Path(__file__).parent.parent / "assets" / "models"

def convert_phobert_to_tfjs():
    """Convert PhoBERT to TensorFlow.js format"""

    print("=" * 60)
    print("PhoBERT → TensorFlow.js Conversion")
    print("=" * 60)

    # Clean output directory
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # Load PhoBERT model
    print("\n[1/5] Loading PhoBERT model from Hugging Face...")
    model_name = "vinai/phobert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = TFAutoModelForMaskedLM.from_pretrained(model_name, from_pt=True)
    print(f"[OK] Loaded {model_name}")

    # Get model info
    num_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    print(f"     Parameters: {num_params:,}")

    # Save tokenizer files
    print("\n[2/5] Saving tokenizer files...")
    tokenizer.save_pretrained(OUTPUT_DIR / "tokenizer")
    print("[OK] Saved tokenizer")

    # Convert vocab for compatibility
    print("\n[3/5] Converting vocabulary...")
    vocab = tokenizer.get_vocab()

    # Save vocab.json
    vocab_path = OUTPUT_DIR / "vocab.json"
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved vocab.json ({len(vocab)} tokens)")

    # Save reverse_vocab.json
    reverse_vocab = {str(id): word for word, id in vocab.items()}
    reverse_vocab_path = OUTPUT_DIR / "reverse_vocab.json"
    with open(reverse_vocab_path, 'w', encoding='utf-8') as f:
        json.dump(reverse_vocab, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved reverse_vocab.json")

    # Save special tokens
    special_tokens = {
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "mask_token": tokenizer.mask_token,
        "mask_token_id": tokenizer.mask_token_id,
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "unk_token": tokenizer.unk_token,
        "unk_token_id": tokenizer.unk_token_id,
    }
    special_tokens_path = OUTPUT_DIR / "special_tokens.json"
    with open(special_tokens_path, 'w', encoding='utf-8') as f:
        json.dump(special_tokens, f, ensure_ascii=False, indent=2)
    print("[OK] Saved special_tokens.json")

    # Convert to TensorFlow.js format
    print("\n[4/5] Converting to TensorFlow.js format...")
    print("     This may take several minutes...")

    # Create a serving signature for the model
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, None], dtype=tf.int32, name='input_ids'),
        tf.TensorSpec(shape=[None, None], dtype=tf.int32, name='attention_mask')
    ])
    def serving_fn(input_ids, attention_mask):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits

    # Create concrete function
    concrete_func = serving_fn.get_concrete_function()

    # Save with TensorFlow.js converter
    tfjs_path = OUTPUT_DIR / "model"
    tfjs.converters.save_keras_model(
        model.roberta,  # Use the base RoBERTa model
        str(tfjs_path),
        quantization_dtype_map={
            'uint8': '*',  # Quantize all weights to uint8 for smaller size
        }
    )

    # Get model size
    model_size = sum(f.stat().st_size for f in tfjs_path.rglob('*') if f.is_file())
    model_size_mb = model_size / (1024 * 1024)
    print(f"[OK] Converted to TensorFlow.js")
    print(f"     Model size: {model_size_mb:.1f} MB")
    print(f"     Location: {tfjs_path}")

    # Copy files to assets
    print("\n[5/5] Copying to React Native assets...")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy model folder
    if (ASSETS_DIR / "tfjs_model").exists():
        shutil.rmtree(ASSETS_DIR / "tfjs_model")
    shutil.copytree(tfjs_path, ASSETS_DIR / "tfjs_model")

    # Copy vocab files
    shutil.copy2(vocab_path, ASSETS_DIR / "vocab.json")
    shutil.copy2(reverse_vocab_path, ASSETS_DIR / "reverse_vocab.json")
    shutil.copy2(special_tokens_path, ASSETS_DIR / "special_tokens.json")

    print("[OK] Copied to assets/models/")

    # Summary
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"Model format: TensorFlow.js")
    print(f"Model size: {model_size_mb:.1f} MB")
    print(f"Quantization: uint8")
    print(f"Vocab size: {len(vocab)} tokens")
    print("\nFiles created:")
    print(f"  • assets/models/tfjs_model/  (model files)")
    print(f"  • assets/models/vocab.json")
    print(f"  • assets/models/reverse_vocab.json")
    print(f"  • assets/models/special_tokens.json")
    print("\nNOTE: TensorFlow.js inference is 3-5x slower than TFLite")
    print("      (~500ms-1s vs ~150-300ms per inference)")
    print("=" * 60)

if __name__ == "__main__":
    convert_phobert_to_tfjs()
