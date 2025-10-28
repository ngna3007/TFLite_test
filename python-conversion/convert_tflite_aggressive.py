"""
Aggressive TFLite Conversion for Mobile AAC
===========================================

This approach uses TensorFlow directly to create the smallest possible model:
1. Load PhoBERT from HuggingFace (TensorFlow version)
2. Convert to TFLite with aggressive quantization
3. Target: <100MB for mobile

STRATEGY:
- Use int8 quantization
- Reduce sequence length to 64 (AAC sentences are short)
- Use TensorFlow's built-in converter
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf
import json
from pathlib import Path

print("=" * 60)
print("Aggressive TFLite Conversion for AAC")
print("=" * 60)

class AggressiveTFLiteConverter:
    def __init__(self, model_name="vinai/phobert-base-v2", output_dir="./output_tflite"):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Load TensorFlow version of PhoBERT"""
        print(f"\n[1/4] Loading PhoBERT (TensorFlow version)...")
        print(f"  Model: {self.model_name}")

        try:
            from transformers import TFAutoModelForMaskedLM, AutoTokenizer

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            print(f"[OK] Tokenizer loaded")

            # Load TensorFlow model WITH LM HEAD (for word predictions)
            print("  Loading TensorFlow model WITH LM HEAD (this may take a minute)...")
            self.model = TFAutoModelForMaskedLM.from_pretrained(
                self.model_name,
                from_pt=True  # Convert from PyTorch if needed
            )
            print(f"[OK] TensorFlow model WITH LM HEAD loaded")

        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            raise

    def create_concrete_function(self, sequence_length=64):
        """Create a concrete function for TFLite conversion"""
        print(f"\n[2/4] Creating concrete function...")
        print(f"  Sequence length: {sequence_length} (shorter for AAC)")

        # Define input signature
        input_spec = {
            'input_ids': tf.TensorSpec([1, sequence_length], tf.int32, name='input_ids'),
            'attention_mask': tf.TensorSpec([1, sequence_length], tf.int32, name='attention_mask'),
        }

        @tf.function(input_signature=[
            tf.TensorSpec([1, sequence_length], tf.int32),
            tf.TensorSpec([1, sequence_length], tf.int32)
        ])
        def model_fn(input_ids, attention_mask):
            # Return logits from LM head [1, 64, vocab_size]
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.logits

        # Get concrete function
        concrete_func = model_fn.get_concrete_function()
        print(f"[OK] Concrete function created")

        return concrete_func

    def convert_to_tflite(self, concrete_func):
        """Convert to TFLite with aggressive quantization"""
        print(f"\n[3/4] Converting to TFLite with INT8 quantization...")
        print("  This will create the smallest possible model")

        # Create converter
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])

        # Apply aggressive optimizations
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]

        # INT8 quantization for weights only
        # Don't specify input/output types - let TF handle it automatically
        # This preserves int32 inputs (token IDs) and float32 outputs (logits)

        # Representative dataset for calibration
        def representative_dataset():
            for _ in range(100):
                # Generate random input for calibration
                input_ids = tf.random.uniform([1, 64], minval=0, maxval=64000, dtype=tf.int32)
                attention_mask = tf.ones([1, 64], dtype=tf.int32)
                yield [input_ids, attention_mask]

        converter.representative_dataset = representative_dataset

        print("  Converting (this will take several minutes)...")
        try:
            tflite_model = converter.convert()

            # Save model
            tflite_path = self.output_dir / "phobert_quantized.tflite"
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)

            size_mb = len(tflite_model) / 1024 / 1024
            print(f"[OK] TFLite model saved: {tflite_path}")
            print(f"  Size: {size_mb:.1f} MB")

            return tflite_path

        except Exception as e:
            print(f"[ERROR] Conversion failed: {e}")
            print("\n  Full error details:")
            import traceback
            traceback.print_exc()
            raise

    def save_vocabulary(self):
        """Save vocabulary files"""
        print(f"\n[4/4] Saving vocabulary files...")

        vocab_dict = self.tokenizer.get_vocab()
        vocab_path = self.output_dir / "vocab.json"
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_dict, f, ensure_ascii=False, indent=2)
        print(f"[OK] Vocabulary saved: {vocab_path}")

        special_tokens_path = self.output_dir / "special_tokens.json"
        with open(special_tokens_path, 'w', encoding='utf-8') as f:
            json.dump(self.tokenizer.special_tokens_map, f, ensure_ascii=False, indent=2)
        print(f"[OK] Special tokens saved: {special_tokens_path}")

    def run_conversion(self):
        """Run the conversion pipeline"""
        try:
            print("\nStarting aggressive TFLite conversion...")
            print(f"  Model: {self.model_name}")
            print(f"  Output: {self.output_dir}")
            print()

            self.load_model()
            concrete_func = self.create_concrete_function(sequence_length=64)
            tflite_path = self.convert_to_tflite(concrete_func)
            self.save_vocabulary()

            print("\n" + "=" * 60)
            print("[SUCCESS] TFLite conversion completed!")
            print("=" * 60)

            print(f"\nGenerated files in {self.output_dir}:")
            for file in sorted(self.output_dir.iterdir()):
                if file.is_file():
                    size = file.stat().st_size
                    if size < 1024:
                        size_str = f"{size} B"
                    elif size < 1024 * 1024:
                        size_str = f"{size / 1024:.1f} KB"
                    else:
                        size_str = f"{size / 1024 / 1024:.1f} MB"
                    print(f"  - {file.name} ({size_str})")

            print("\nREADY FOR MOBILE!")
            print(f"  Copy {tflite_path.name} to your React Native assets folder")

        except Exception as e:
            print(f"\n[ERROR] Conversion failed: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    converter = AggressiveTFLiteConverter()
    converter.run_conversion()
