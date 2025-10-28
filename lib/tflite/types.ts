/**
 * TypeScript Type Definitions for TFLite Integration
 * ==================================================
 *
 * WHY WE NEED TYPES:
 * - TypeScript provides type safety and autocomplete
 * - Helps catch errors at compile time, not runtime
 * - Makes the code self-documenting
 *
 * KNOWLEDGE SOURCE:
 * - react-native-fast-tflite documentation
 * - TensorFlow Lite model specs
 * - PhoBERT architecture
 */

/**
 * TFLite Model Interface
 *
 * EXPLANATION:
 * This represents a loaded TensorFlow Lite model
 * The react-native-fast-tflite library returns this type
 *
 * IMPORTANT: Based on react-native-fast-tflite v1.6.1 actual API
 */
export interface TFLiteModel {
  /**
   * Run inference on the model
   *
   * @param inputs - Array of input tensors for PhoBERT: [input_ids, attention_mask]
   * @returns Output tensor (embeddings from PhoBERT)
   *
   * EXPLANATION:
   * - Input: Array of typed arrays [Int32Array, Int32Array]
   * - Output: Float32Array (embeddings), shape [1, 64, 768] flattened
   */
  run(inputs: (Int32Array | Float32Array)[]): Promise<Float32Array>

  /**
   * Model input details (property, not method)
   *
   * EXPLANATION:
   * Array of input tensor information
   * - Shape: [1, 64] for PhoBERT input_ids and attention_mask
   * - Type: int32 (integer token IDs)
   */
  inputs: TensorInfo[]

  /**
   * Model output details (property, not method)
   *
   * EXPLANATION:
   * Array of output tensor information
   * - Shape: [1, 64, 768] for PhoBERT
   * - Type: float32 (embeddings)
   */
  outputs: TensorInfo[]

  /**
   * Close and release model resources
   *
   * EXPLANATION:
   * Free memory when you're done with the model
   * Important for mobile to avoid memory leaks
   */
  close(): void
}

/**
 * Tensor Information
 *
 * EXPLANATION:
 * Describes the shape and type of input/output tensors
 * Based on actual react-native-fast-tflite API
 */
export interface TensorInfo {
  /** Tensor name (e.g., "input_ids", "last_hidden_state") */
  name: string

  /** Tensor shape (e.g., [1, 64] or [1, 64, 768]) */
  shape: number[]

  /** Data type (e.g., "int32", "float32") */
  dataType: string
}

/**
 * PhoBERT Model Configuration
 *
 * EXPLANATION:
 * Settings for your PhoBERT model
 */
export interface PhoBERTConfig {
  /**
   * Maximum sequence length
   *
   * DEFAULT: 128 tokens
   * WHY: Good balance for AAC (short sentences)
   * - Shorter = faster inference
   * - Longer = more context
   */
  maxLength: number

  /**
   * Hidden dimension size
   *
   * VALUE: 768 for phobert-base
   * WHY: This is the size of BERT embeddings
   * - base: 768
   * - large: 1024
   */
  hiddenSize: number

  /**
   * Vocabulary size
   *
   * VALUE: ~64,000 for PhoBERT
   * WHY: Number of unique tokens/words the model knows
   */
  vocabSize: number

  /**
   * Enable GPU acceleration
   *
   * DEFAULT: true
   * WHY: 2-4x faster on mobile GPUs
   * - iOS: CoreML/Metal
   * - Android: GPU Delegate/NNAPI
   */
  useGPU: boolean
}

/**
 * Token Information
 *
 * EXPLANATION:
 * Maps tokens to IDs and vice versa
 * Loaded from vocab.json and reverse_vocab.json
 */
export interface TokenVocabulary {
  /** Word/token → ID mapping */
  vocab: Record<string, number>

  /** ID → Word/token mapping */
  reverseVocab: Record<number, string>

  /** Special tokens (mask, pad, etc.) */
  specialTokens: SpecialTokens
}

/**
 * Special Tokens
 *
 * EXPLANATION:
 * Special tokens used by BERT models
 * Each has a specific purpose
 */
export interface SpecialTokens {
  /** Mask token for prediction: "<mask>" */
  maskToken: string
  maskTokenId: number

  /** Padding token: "<pad>" */
  padToken: string
  padTokenId: number

  /** Unknown token: "<unk>" (for words not in vocabulary) */
  unkToken: string
  unkTokenId: number

  /** Beginning of sequence: "<s>" */
  bosToken: string
  bosTokenId: number

  /** End of sequence: "</s>" */
  eosToken: string
  eosTokenId: number
}

/**
 * Tokenized Input
 *
 * EXPLANATION:
 * Result of tokenizing text for model input
 */
export interface TokenizedInput {
  /**
   * Token IDs
   *
   * EXAMPLE: [0, 123, 456, 4, 2, 1, 1, ...] (padded to maxLength)
   * WHERE:
   * - 0 = <s> (start)
   * - 123, 456 = word tokens
   * - 4 = <mask> (for prediction)
   * - 2 = </s> (end)
   * - 1 = <pad> (padding)
   */
  inputIds: number[]

  /**
   * Attention mask
   *
   * EXPLANATION:
   * Tells the model which tokens to pay attention to
   * - 1 = real token (attend)
   * - 0 = padding (ignore)
   *
   * EXAMPLE: [1, 1, 1, 1, 1, 0, 0, ...] (1s for real tokens, 0s for padding)
   */
  attentionMask: number[]

  /**
   * Original tokens (before converting to IDs)
   *
   * EXAMPLE: ["<s>", "Tôi", "đang", "<mask>", "</s>"]
   */
  tokens: string[]
}

/**
 * Word Prediction Result
 *
 * EXPLANATION:
 * Result from predicting a masked word
 * Used for AAC word suggestions
 */
export interface WordPrediction {
  /**
   * Predicted word
   *
   * EXAMPLE: "học" (studying)
   */
  word: string

  /**
   * Token ID
   *
   * EXAMPLE: 1234
   */
  tokenId: number

  /**
   * Confidence score (0-1)
   *
   * EXPLANATION:
   * Higher = more confident
   * - >0.5 = High confidence
   * - 0.1-0.5 = Medium confidence
   * - <0.1 = Low confidence
   */
  score: number

  /**
   * Rank (1 = most likely)
   *
   * EXPLANATION:
   * Position in the ranked list of predictions
   */
  rank: number
}

/**
 * Model Loading Options
 *
 * EXPLANATION:
 * Options for loading the TFLite model
 */
export interface ModelLoadOptions {
  /**
   * Use GPU acceleration
   *
   * DEFAULT: true
   * WHY: Much faster on mobile
   */
  useGPU?: boolean

  /**
   * Number of threads (CPU only)
   *
   * DEFAULT: 4
   * WHY: More threads = faster, but uses more battery
   */
  numThreads?: number

  /**
   * Enable XNNPack delegate (advanced optimization)
   *
   * DEFAULT: true
   * WHY: Optimizes for ARM CPUs (common on mobile)
   */
  useXNNPack?: boolean
}

/**
 * Model Performance Metrics
 *
 * EXPLANATION:
 * Track model performance for optimization
 */
export interface PerformanceMetrics {
  /** Time to load model (ms) */
  loadTime: number

  /** Time for single inference (ms) */
  inferenceTime: number

  /** Model size in memory (MB) */
  memoryUsage: number

  /** Is GPU being used? */
  usingGPU: boolean
}

/**
 * Default PhoBERT Configuration
 *
 * EXPLANATION:
 * Sensible defaults for PhoBERT-base-v2
 * These match the conversion settings
 */
export const DEFAULT_PHOBERT_CONFIG: PhoBERTConfig = {
  maxLength: 64,       // From TFLite model (model.inputs[0].shape = [1, 64])
  hiddenSize: 768,     // PhoBERT-base
  vocabSize: 64001,    // PhoBERT vocabulary
  useGPU: true,        // Enable GPU by default
}

/**
 * Model Paths
 *
 * EXPLANATION:
 * Where to find model files in the app bundle
 */
export const MODEL_PATHS = {
  /** TFLite model file */
  model: require('../../assets/models/phobert_quantized.tflite'),

  /** Vocabulary (word → ID) */
  vocab: require('../../assets/models/vocab.json'),

  /** Reverse vocabulary (ID → word) */
  reverseVocab: require('../../assets/models/reverse_vocab.json'),

  /** Special tokens */
  specialTokens: require('../../assets/models/special_tokens.json'),
} as const
