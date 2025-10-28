# PhoBERT to TensorFlow Lite Conversion Guide

## 📚 What You'll Learn

This guide teaches you how to:
1. **Convert PhoBERT** (Vietnamese BERT) to TensorFlow Lite
2. **Apply quantization** to reduce model size 4x
3. **Extract vocabulary** for mobile tokenization
4. **Test the model** to ensure it works correctly
5. **Understand** every step of the process

---

## 🎯 Goal

Convert PhoBERT from a 540MB PyTorch model to a ~135MB quantized TFLite model that can run offline on mobile devices for AAC (Augmentative and Alternative Communication) word prediction.

---

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Disk Space**: 5GB free (for model downloads and conversion)
- **Internet**: Required for first-time model download

### Knowledge Prerequisites
- Basic Python programming
- Understanding of command line/terminal
- (Optional) Familiarity with BERT models helps but not required

---

## 🚀 Step-by-Step Guide

### **Step 1: Set Up Python Environment**

**WHY**: We need an isolated environment to avoid conflicts with other Python projects.

```bash
# Navigate to the python-conversion directory
cd python-conversion

# Create a virtual environment (recommended)
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# You should see (venv) in your terminal prompt
```

**WHAT HAPPENED**:
- Created an isolated Python environment
- All packages will install here, not globally
- This prevents version conflicts

---

### **Step 2: Install Dependencies**

**WHY**: We need specific libraries for model conversion.

```bash
# Install all required packages
pip install -r requirements.txt

# This installs:
# - transformers: To load PhoBERT
# - tensorflow: For TFLite conversion
# - optimum: For easy model export
# - numpy, sentencepiece, protobuf: Supporting libraries
```

**EXPECTED OUTPUT**:
```
Successfully installed transformers-4.35.0 tensorflow-2.15.0 ...
```

**TIME**: 5-10 minutes depending on internet speed

**TROUBLESHOOTING**:
- If pip fails, try: `pip install --upgrade pip`
- If tensorflow fails on M1/M2 Mac, use: `pip install tensorflow-macos`

---

### **Step 3: Run the Conversion Script**

**WHY**: This converts PhoBERT to a mobile-friendly format.

```bash
# Run the conversion
python convert_phobert_to_tflite.py
```

**WHAT HAPPENS** (explained step by step):

#### 3.1 Download PhoBERT (~540MB)
```
[1/5] Loading PhoBERT model and tokenizer...
This may take a few minutes on first run (downloading ~540MB)
```

**EXPLANATION**:
- Downloads from Hugging Face: https://huggingface.co/vinai/phobert-base-v2
- Model has 135M parameters (weights)
- First run downloads, subsequent runs use cache
- Cache location: `~/.cache/huggingface/`

#### 3.2 Create Representative Dataset
```
[2/5] Creating representative dataset for quantization...
Generating 100 sample inputs...
```

**EXPLANATION**:
- Quantization needs example inputs to understand data ranges
- We use 100 Vietnamese sentences
- These help the converter choose optimal scaling factors
- More samples = better quality but slower conversion

#### 3.3 Convert to TFLite with Quantization
```
[3/5] Converting to TensorFlow Lite...
Quantization: Enabled (int8 dynamic range)
```

**EXPLANATION**:
- **Dynamic Range Quantization**: Converts weights from float32 (4 bytes) to int8 (1 byte)
- **Result**: 4x size reduction (540MB → 135MB)
- **Accuracy loss**: Only 1-2% (acceptable for AAC)
- **Speed gain**: 2-4x faster inference on mobile

**TECHNICAL DETAILS**:
```python
# What happens internally:
Original weight: 0.12345678 (float32, 4 bytes)
                      ↓
Quantized weight: 42 (int8, 1 byte)
                      ↓
Scale factor: 0.00294 (stored separately)
                      ↓
During inference: 42 × 0.00294 ≈ 0.12345 (dequantized)
```

#### 3.4 Save Tokenizer Vocabulary
```
[4/5] Saving tokenizer vocabulary...
✓ Vocabulary saved: output/vocab.json
```

**EXPLANATION**:
- Exports 64,000+ Vietnamese words/subwords
- Creates 3 files:
  - `vocab.json`: word → ID mapping (for encoding)
  - `reverse_vocab.json`: ID → word mapping (for decoding)
  - `special_tokens.json`: Special tokens like <mask>, <pad>

**WHY NEEDED**: Mobile apps can't use the full transformers library. These JSON files let you tokenize text in JavaScript.

#### 3.5 Create Documentation
```
[5/5] Creating README documentation...
✓ README created: output/README.md
```

**EXPLANATION**: Generates usage instructions for mobile developers.

---

### **Step 4: Verify the Conversion**

**WHY**: Make sure the model works before deploying to mobile.

```bash
# Run the test script
python test_tflite_model.py
```

**WHAT IT TESTS**:

1. **Model Loading**
   ```
   ✓ Model loaded: output/phobert_quantized.tflite
   Input shape: [1, 128]  # 1 batch, 128 tokens max
   Output shape: [1, 128, 768]  # 768 = hidden dimension
   ```

2. **Vocabulary Loading**
   ```
   ✓ Vocabulary loaded: 64,001 tokens
   ✓ Special tokens loaded
   ```

3. **Basic Inference**
   ```
   TEST 1: Basic Inference
   Input: "Tôi là sinh_viên" (I am a student)
   Output shape: (1, 128, 768)
   ✓ Basic inference successful
   ```

4. **Masked Prediction** (for AAC)
   ```
   TEST 2: Masked Word Prediction
   Input: "Tôi đang <mask>" (I am [MASK])
   Mask position: 3
   ✓ Masked prediction successful
   ```

**SUCCESS OUTPUT**:
```
✓ ALL TESTS PASSED!
Model is ready for mobile deployment.
```

---

## 📂 Output Files Explained

After conversion, you'll have these files in `output/`:

### 1. `phobert_quantized.tflite` (~135MB)
**WHAT**: The converted model, ready for mobile
**FORMAT**: TensorFlow Lite binary
**USAGE**: Load with react-native-fast-tflite
```javascript
const model = await loadTensorflowModel(require('./phobert_quantized.tflite'))
```

### 2. `vocab.json` (~2MB)
**WHAT**: Word → ID mapping
**FORMAT**: JSON object
**USAGE**: Convert text to token IDs
```json
{
  "Tôi": 123,
  "là": 456,
  "<mask>": 4,
  ...
}
```

### 3. `reverse_vocab.json` (~2MB)
**WHAT**: ID → Word mapping
**FORMAT**: JSON object
**USAGE**: Convert predictions back to words
```json
{
  "123": "Tôi",
  "456": "là",
  "4": "<mask>",
  ...
}
```

### 4. `special_tokens.json` (<1KB)
**WHAT**: Special tokens and their IDs
**FORMAT**: JSON object
```json
{
  "mask_token": "<mask>",
  "mask_token_id": 4,
  "pad_token": "<pad>",
  "pad_token_id": 1,
  ...
}
```

### 5. `README.md`
**WHAT**: Usage instructions for mobile integration

---

## 🔬 Deep Dive: How Quantization Works

### Before Quantization (Float32)
```
Weight value: 0.12345678
Storage: 32 bits (4 bytes)
Range: -3.4e38 to 3.4e38
Precision: ~7 decimal digits
```

### After Quantization (Int8)
```
Weight value: 42
Storage: 8 bits (1 byte)
Range: -128 to 127
Precision: 256 discrete values
```

### The Magic: Scale and Zero-Point
```python
# Quantization formula:
quantized_value = round(real_value / scale) + zero_point

# Dequantization formula:
real_value = (quantized_value - zero_point) * scale

# Example:
real_weight = 0.12345
scale = 0.00294
zero_point = 0

quantized = round(0.12345 / 0.00294) + 0 = 42
dequantized = (42 - 0) * 0.00294 = 0.12348  # Close enough!
```

### Why It Works for BERT
- BERT weights are mostly small values (-1 to 1)
- 256 discrete values (int8) are enough to represent them
- Accuracy loss is minimal (1-2%)
- But size reduces 4x and speed increases 2-4x!

---

## 🐛 Troubleshooting

### Problem: "Out of Memory" during conversion
**SOLUTION**:
```bash
# Reduce representative dataset size
# Edit convert_phobert_to_tflite.py, line 170:
num_samples=50  # Instead of 100
```

### Problem: "Model not found" when testing
**SOLUTION**:
```bash
# Make sure conversion completed successfully
ls output/  # Should show phobert_quantized.tflite

# If missing, re-run conversion:
python convert_phobert_to_tflite.py
```

### Problem: Conversion is very slow (>15 minutes)
**EXPLANATION**: Normal on first run! The script:
1. Downloads 540MB model (5 min)
2. Converts TensorFlow format (3 min)
3. Applies quantization (5 min)
4. Saves outputs (1 min)

**SPEED UP**: Use GPU
```bash
pip install tensorflow[and-cuda]
```

### Problem: "ImportError: No module named transformers"
**SOLUTION**:
```bash
# Make sure virtual environment is activated
# Look for (venv) in terminal prompt

# Reinstall dependencies
pip install -r requirements.txt
```

---

## 📊 Performance Comparison

| Metric | Original (Float32) | Quantized (Int8) |
|--------|-------------------|------------------|
| **Size** | 540 MB | 135 MB (4x smaller) |
| **Inference Time** | 200-400ms | 50-200ms (2-4x faster) |
| **Accuracy** | 100% (baseline) | ~98-99% |
| **Memory Usage** | ~600 MB RAM | ~150 MB RAM |
| **Mobile Viability** | ❌ Too large | ✅ Good for mobile |

---

## 🎓 Key Concepts Learned

### 1. Model Conversion
- **PyTorch → TensorFlow → TFLite**: The conversion pipeline
- **WHY**: Mobile devices use TFLite runtime, not PyTorch

### 2. Quantization
- **Purpose**: Reduce size and increase speed
- **Types**: Dynamic range (used here), full integer, float16
- **Trade-off**: Size/speed vs accuracy

### 3. Tokenization
- **Encoding**: Text → Token IDs → Model input
- **Decoding**: Model output → Token IDs → Text
- **Vocabulary**: The dictionary of all known words/subwords

### 4. Masked Language Modeling
- **Concept**: Predict missing words from context
- **Usage**: Perfect for AAC word prediction
- **Example**: "Tôi đang <mask>" → predict: "học", "ăn", "ngủ"

### 5. Vietnamese NLP
- **Challenge**: Word segmentation required
- **Example**: "sinh viên" → "sinh_viên" (compound word)
- **Tool**: RDRsegmenter (will implement in mobile next)

---

## 🚀 Next Steps

Now that you have a working TFLite model, the next steps are:

1. ✅ **Convert model to TFLite** ← YOU ARE HERE
2. ⬜ **Integrate into React Native** (next section)
3. ⬜ **Implement Vietnamese tokenizer in JavaScript**
4. ⬜ **Build AAC keyboard UI**
5. ⬜ **Test on real devices**
6. ⬜ **Optimize performance**

Ready to move to the next step? Let's integrate this into your Expo app!

---

## 📚 Additional Resources

### Official Documentation
- [TensorFlow Lite Guide](https://www.tensorflow.org/lite/guide)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PhoBERT Paper](https://arxiv.org/abs/2003.00744)

### Tutorials
- [Post-Training Quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [BERT Explained](https://jalammar.github.io/illustrated-bert/)

### Community
- [Hugging Face Forums](https://discuss.huggingface.co/)
- [TensorFlow Lite Discussion](https://github.com/tensorflow/tensorflow/discussions)

---

## ❓ Questions?

If you have questions about:
- **Conversion process**: Review the comments in `convert_phobert_to_tflite.py`
- **Testing**: Review the comments in `test_tflite_model.py`
- **Theory**: Read the "Deep Dive" sections above
- **Errors**: Check the "Troubleshooting" section

---

**Made with ❤️ for AAC accessibility in Vietnam**
