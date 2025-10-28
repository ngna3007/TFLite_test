"""
Generate reverse_vocab.json from vocab.json
============================================

This script creates the reverse vocabulary mapping (ID -> word)
needed by the tokenizer's idToToken() method.

EXPLANATION:
- vocab.json: {"word": id} - used for encoding text to IDs
- reverse_vocab.json: {"id": "word"} - used for decoding IDs back to text

This is needed for word prediction, where the model outputs token IDs
and we need to convert them back to readable Vietnamese words.
"""

import json
from pathlib import Path

def generate_reverse_vocab():
    """Generate reverse vocabulary from vocab.json"""

    # Paths
    assets_dir = Path(__file__).parent.parent / "assets" / "models"
    vocab_path = assets_dir / "vocab.json"
    reverse_vocab_path = assets_dir / "reverse_vocab.json"

    print("=" * 60)
    print("Generating reverse_vocab.json")
    print("=" * 60)

    # Load vocab.json
    print(f"\n[1/2] Loading vocab.json...")
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    print(f"[OK] Loaded {len(vocab)} tokens")

    # Create reverse mapping (ID -> word)
    print(f"\n[2/2] Creating reverse mapping...")
    reverse_vocab = {str(id): word for word, id in vocab.items()}
    print(f"[OK] Created reverse mapping with {len(reverse_vocab)} entries")

    # Save reverse_vocab.json
    print(f"\n[3/3] Saving reverse_vocab.json...")
    with open(reverse_vocab_path, 'w', encoding='utf-8') as f:
        json.dump(reverse_vocab, f, ensure_ascii=False, indent=2)

    size_kb = reverse_vocab_path.stat().st_size / 1024
    print(f"[OK] Saved to: {reverse_vocab_path}")
    print(f"     Size: {size_kb:.1f} KB")

    print("\n" + "=" * 60)
    print("[SUCCESS] reverse_vocab.json generated!")
    print("=" * 60)
    print("\nYou can now run the React Native app.")

if __name__ == "__main__":
    generate_reverse_vocab()
