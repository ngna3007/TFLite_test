/**
 * PhoBERT TFLite Model Loader
 * ============================
 *
 * This module handles loading and managing the PhoBERT TFLite model
 * It provides a clean API for the rest of the app to use
 *
 * RESPONSIBILITIES:
 * 1. Load the TFLite model file
 * 2. Load vocabulary files
 * 3. Configure GPU acceleration
 * 4. Track performance metrics
 * 5. Handle errors gracefully
 *
 * KNOWLEDGE SOURCE:
 * - react-native-fast-tflite docs: https://github.com/mrousavy/react-native-fast-tflite
 * - TensorFlow Lite mobile guide: https://www.tensorflow.org/lite/guide
 */

import { Asset } from 'expo-asset'
import * as FileSystem from 'expo-file-system/legacy'
import { loadTensorflowModel } from 'react-native-fast-tflite'
import type {
  ModelLoadOptions,
  PerformanceMetrics,
  PhoBERTConfig,
  SpecialTokens,
  TFLiteModel,
  TokenVocabulary,
} from './types'
import { DEFAULT_PHOBERT_CONFIG } from './types'

/**
 * PhoBERT Model Manager
 *
 * EXPLANATION:
 * This class wraps all model operations in a clean API
 * It's a singleton - only one instance should exist
 *
 * USAGE:
 * ```typescript
 * const modelManager = PhoBERTModelManager.getInstance()
 * await modelManager.initialize()
 * const predictions = await modelManager.predict(text)
 * ```
 */
export class PhoBERTModelManager {
  // Singleton instance
  // EXPLANATION: We only want one model loaded at a time (saves memory)
  private static instance: PhoBERTModelManager | null = null

  // Model and vocabulary
  private model: TFLiteModel | null = null
  private vocabulary: TokenVocabulary | null = null

  // Configuration
  private config: PhoBERTConfig = DEFAULT_PHOBERT_CONFIG

  // State tracking
  private isInitialized = false
  private isLoading = false

  // Performance metrics
  private metrics: PerformanceMetrics = {
    loadTime: 0,
    inferenceTime: 0,
    memoryUsage: 0,
    usingGPU: false,
  }

  /**
   * Private constructor (singleton pattern)
   *
   * EXPLANATION:
   * Use getInstance() instead of new PhoBERTModelManager()
   * This ensures only one model is loaded
   */
  private constructor() {
    console.log('📦 PhoBERTModelManager created')
  }

  /**
   * Get singleton instance
   *
   * EXPLANATION:
   * Always returns the same instance
   * Lazy initialization - creates instance on first call
   */
  public static getInstance(): PhoBERTModelManager {
    if (!PhoBERTModelManager.instance) {
      PhoBERTModelManager.instance = new PhoBERTModelManager()
    }
    return PhoBERTModelManager.instance
  }

  /**
   * Initialize the model and vocabulary
   *
   * EXPLANATION:
   * This is the main setup function. Call this once when your app starts.
   *
   * STEPS:
   * 1. Load vocabulary files (JSON)
   * 2. Load TFLite model (binary)
   * 3. Configure GPU acceleration
   * 4. Verify model is working
   *
   * @param options - Model loading options
   * @returns Promise that resolves when ready
   *
   * WHY ASYNC:
   * Loading files from disk takes time (2-5 seconds)
   * We don't want to block the UI thread
   */
  public async initialize(options: ModelLoadOptions = {}): Promise<void> {
    // Guard: Don't initialize twice
    if (this.isInitialized) {
      console.log('✓ Model already initialized')
      return
    }

    // Guard: Don't initialize while already loading
    if (this.isLoading) {
      console.log(' Model is already loading, waiting...')
      // Wait for existing initialization to complete
      while (this.isLoading) {
        await new Promise(resolve => setTimeout(resolve, 100))
      }
      return
    }

    this.isLoading = true
    const startTime = Date.now()

    try {
      console.log('Initializing PhoBERT model...')

      // STEP 1: Load vocabulary files
      // EXPLANATION: These are small JSON files (~2MB each)
      // They load quickly (< 500ms)
      console.log('  [1/3] Loading vocabulary...')
      await this.loadVocabulary()
      console.log('  ✓ Vocabulary loaded')

      // STEP 2: Load TFLite model
      // EXPLANATION: This is the big file (~179MB with LM head)
      // Takes 2-5 seconds depending on device
      console.log('  [2/3] Loading TFLite model...')
      await this.loadModel(options)
      console.log('  ✓ Model loaded')

      // STEP 3: Verify model works
      // EXPLANATION: Run a quick test inference to catch errors early
      console.log('  [3/3] Verifying model...')
      await this.verifyModel()
      console.log('  ✓ Model verified')

      // Calculate load time
      this.metrics.loadTime = Date.now() - startTime
      this.isInitialized = true

      console.log(' PhoBERT initialized successfully!')
      console.log(`   Load time: ${this.metrics.loadTime}ms`)
      console.log(`   Using GPU: ${this.metrics.usingGPU}`)
    } catch (error) {
      console.error(' Failed to initialize PhoBERT:', error)
      throw new Error(`Model initialization failed: ${error}`)
    } finally {
      this.isLoading = false
    }
  }

  /**
   * Load vocabulary files
   *
   * EXPLANATION:
   * Loads the three JSON files we created during conversion:
   * 1. vocab.json - word → ID
   * 2. reverse_vocab.json - ID → word
   * 3. special_tokens.json - special tokens
   *
   * WHY SEPARATE FILES:
   * - Easier to debug and inspect
   * - Can reload vocabulary without reloading model
   * - Mobile apps can't use Python's transformers library
   */
  private async loadVocabulary(): Promise<void> {
    try {
      // EXPLANATION: require() loads JSON files at build time
      // They're bundled with your app (no network needed)

      // Load vocab (word → ID mapping)
      const vocab = require('../../assets/models/vocab.json')
      console.log(`    • vocab.json: ${Object.keys(vocab).length} tokens`)

      // Load reverse vocab (ID → word mapping)
      const reverseVocab = require('../../assets/models/reverse_vocab.json')
      console.log(`    • reverse_vocab.json: ${Object.keys(reverseVocab).length} tokens`)

      // Load special tokens (from JSON with snake_case keys)
      const specialTokensRaw = require('../../assets/models/special_tokens.json')
      console.log(`    • special_tokens.json loaded`)

      // Transform to TypeScript interface format (camelCase + IDs)
      // EXPLANATION: JSON has "mask_token", we need "maskToken" + "maskTokenId"
      const specialTokens: SpecialTokens = {
        maskToken: specialTokensRaw.mask_token,
        maskTokenId: vocab[specialTokensRaw.mask_token] || 0,

        padToken: specialTokensRaw.pad_token,
        padTokenId: vocab[specialTokensRaw.pad_token] || 0,

        unkToken: specialTokensRaw.unk_token,
        unkTokenId: vocab[specialTokensRaw.unk_token] || 0,

        bosToken: specialTokensRaw.bos_token,
        bosTokenId: vocab[specialTokensRaw.bos_token] || 0,

        eosToken: specialTokensRaw.eos_token,
        eosTokenId: vocab[specialTokensRaw.eos_token] || 0,
      }

      console.log(`    • Special tokens:`, {
        mask: `${specialTokens.maskToken} (ID: ${specialTokens.maskTokenId})`,
        pad: `${specialTokens.padToken} (ID: ${specialTokens.padTokenId})`,
        unk: `${specialTokens.unkToken} (ID: ${specialTokens.unkTokenId})`,
      })

      // Store in instance
      this.vocabulary = {
        vocab,
        reverseVocab,
        specialTokens,
      }
    } catch (error) {
      // EXPLANATION: If this fails, the model files probably aren't in assets/models/
      throw new Error(`Failed to load vocabulary: ${error}. Did you copy the files to assets/models/?`)
    }
  }

  /**
   * Load TFLite model
   *
   * EXPLANATION:
   * Uses react-native-fast-tflite to load the .tflite file
   * This is the quantized PhoBERT model (~135MB)
   *
   * PERFORMANCE NOTES:
   * - First load: 2-5 seconds (reads from disk)
   * - Subsequent loads: Faster (OS caches it)
   * - Memory usage: ~150MB during inference
   *
   * @param options - GPU and threading options
   */
  private async loadModel(options: ModelLoadOptions): Promise<void> {
    try {
      // EXPLANATION: loadTensorflowModel() is from react-native-fast-tflite
      // It loads the model and returns a handle for inference
      // SOURCE: https://github.com/mrousavy/react-native-fast-tflite#usage

      // Get model path/module
      const modelModule = require('../../assets/models/phobert_quantized.tflite')

      console.log(`    • Model module: ${modelModule}`)
      console.log(`    • Model module type: ${typeof modelModule}`)

      // Resolve to local file path
      let localPath: string

      if (typeof modelModule === 'number') {
        // Development build with Metro - download and cache locally
        console.log(`    • Metro detected, downloading asset...`)

        const asset = Asset.fromModule(modelModule)

        // Get the Metro URL
        const assetUri = asset.uri
        console.log(`    • Asset URI: ${assetUri}`)

        // Create cache file path
        const cacheDir = FileSystem.cacheDirectory
        if (!cacheDir) {
          throw new Error('FileSystem.cacheDirectory is undefined - check expo-file-system installation')
        }
        const cacheFileName = 'phobert_quantized.tflite'
        const cachePath = `${cacheDir}${cacheFileName}`

        console.log(`    • Cache directory: ${cacheDir}`)
        console.log(`    • Cache path: ${cachePath}`)

        // Check if already cached
        const fileInfo = await FileSystem.getInfoAsync(cachePath)
        const expectedSize = 179 * 1024 * 1024 // 179MB in bytes (model with LM head)
        const sizeTolerance = 2 * 1024 * 1024 // 2MB tolerance

        if (fileInfo.exists && fileInfo.size && Math.abs(fileInfo.size - expectedSize) < sizeTolerance) {
          console.log(`    • Using cached model (${Math.round(fileInfo.size / 1024 / 1024)}MB)`)
          localPath = cachePath
        } else {
          // Delete old cached file if it exists and is wrong size
          if (fileInfo.exists) {
            console.log(`    • Cached file has wrong size (${Math.round(fileInfo.size! / 1024 / 1024)}MB), deleting...`)
            await FileSystem.deleteAsync(cachePath, { idempotent: true })
          }

          // Download from Metro to cache with progress tracking
          console.log(`    • Downloading from Metro (179MB with LM head, this may take 1-3 minutes)...`)
          console.log(`    • TIP: If download keeps failing, model is already in device cache`)

          let downloadSuccess = false
          try {
            const downloadResumable = FileSystem.createDownloadResumable(
              assetUri,
              cachePath,
              {},
              (downloadProgress) => {
                const progress = downloadProgress.totalBytesWritten / downloadProgress.totalBytesExpectedToWrite
                const progressPercent = (progress * 100).toFixed(1)
                const downloadedMB = (downloadProgress.totalBytesWritten / 1024 / 1024).toFixed(1)
                const totalMB = (downloadProgress.totalBytesExpectedToWrite / 1024 / 1024).toFixed(1)

                console.log(`    • Download progress: ${progressPercent}% (${downloadedMB}/${totalMB}MB)`)
              }
            )

            const downloadResult = await downloadResumable.downloadAsync()
            if (downloadResult) {
              console.log(`    • Downloaded to: ${downloadResult.uri}`)
              downloadSuccess = true
            }
          } catch (downloadError) {
            console.error(`    ✗ Download error: ${downloadError}`)
            console.log(`    • Checking if file was partially saved...`)
          }

          // Check file size even if download "failed" (might have actually completed)
          const downloadedInfo = await FileSystem.getInfoAsync(cachePath)
          if (!downloadedInfo.exists || !downloadedInfo.size) {
            await FileSystem.deleteAsync(cachePath, { idempotent: true })
            throw new Error('Download failed - file does not exist. Metro might have timed out. Try: 1) Restart Metro, or 2) Use a production build with bundled model.')
          }

          const downloadedSize = downloadedInfo.size
          const downloadedSizeMB = Math.round(downloadedSize / 1024 / 1024)
          console.log(`    • File on disk: ${downloadedSizeMB}MB`)

          // Check if file is complete enough (within tolerance)
          if (Math.abs(downloadedSize - expectedSize) >= sizeTolerance) {
            console.error(`    ✗ Downloaded file size mismatch!`)
            console.error(`    ✗ Expected: ${Math.round(expectedSize / 1024 / 1024)}MB`)
            console.error(`    ✗ Got: ${downloadedSizeMB}MB`)
            console.error(`    ✗ Deleting incomplete file...`)
            await FileSystem.deleteAsync(cachePath, { idempotent: true })
            throw new Error(`Download incomplete: expected ${Math.round(expectedSize / 1024 / 1024)}MB, got ${downloadedSizeMB}MB. Metro download is unstable for large files. Solution: Build production APK with model bundled.`)
          }

          console.log(`    ✓ File size validated: ${downloadedSizeMB}MB`)
          localPath = cachePath
        }
      } else {
        // Production build - model is bundled in APK
        localPath = modelModule
      }

      console.log(`    • Loading TFLite from: ${localPath}`)

      // Load the model
      // EXPLANATION: This reads the file and initializes TensorFlow Lite
      // TFLite accepts either require() or { url: string } format
      const modelSource: any = typeof modelModule === 'number'
        ? { url: localPath }  // Dev mode: use file:// path
        : localPath            // Production: use bundled path

      // Load and cast to our interface (react-native-fast-tflite doesn't export types)
      this.model = await loadTensorflowModel(modelSource) as any as TFLiteModel

      console.log(`    • Model loaded successfully!`)
      console.log(`    • Model type: ${typeof this.model}`)
      if (this.model) {
        console.log(`    • Model properties:`, Object.keys(this.model))
        console.log(`    • Model methods:`, Object.getOwnPropertyNames(Object.getPrototypeOf(this.model)))
      }

      // FUTURE: Configure GPU/threading
      // EXPLANATION: react-native-fast-tflite auto-detects GPU
      // For manual control, you'd use TensorFlow Lite delegates
      // (not yet exposed in this library's API)
      this.metrics.usingGPU = options.useGPU ?? true

      // Get model info using inputs/outputs properties
      if (this.model.inputs && this.model.outputs) {
        console.log(`    • Model inputs:`, this.model.inputs)
        console.log(`    • Model outputs:`, this.model.outputs)

        // Extract shape info if available
        if (Array.isArray(this.model.inputs) && this.model.inputs.length > 0) {
          const firstInput = this.model.inputs[0]
          if (firstInput.shape) {
            console.log(`    • Input shape: ${firstInput.shape}`)
          }
        }

        if (Array.isArray(this.model.outputs) && this.model.outputs.length > 0) {
          const firstOutput = this.model.outputs[0]
          if (firstOutput.shape) {
            console.log(`    • Output shape: ${firstOutput.shape}`)
          }
        }
      } else {
        console.log(`    • Model API: inputs/outputs not available, skipping shape verification`)
      }
    } catch (error) {
      throw new Error(`Failed to load TFLite model: ${error}. Did you run the Python conversion script?`)
    }
  }

  /**
   * Verify model works correctly
   *
   * EXPLANATION:
   * Run a quick test inference with dummy data
   * This catches errors before the user tries to use it
   *
   * WHY IMPORTANT:
   * - Model might be corrupted
   * - Wrong model file
   * - Memory issues
   * Better to fail fast than during user interaction!
   */
  private async verifyModel(): Promise<void> {
    if (!this.model) {
      throw new Error('Model not loaded')
    }

    try {
      // Create dummy inputs (all zeros)
      // EXPLANATION: Model expects TWO inputs - input_ids and attention_mask
      // Use actual model input shape from model.inputs
      const inputShape = this.model.inputs[0].shape
      const seqLength = inputShape[inputShape.length - 1] // Last dimension is sequence length

      console.log(`    • Creating test input with sequence length: ${seqLength}`)

      const dummyInputIds = new Int32Array(seqLength)
      dummyInputIds.fill(0) // Fill with zeros (pad token)

      const dummyAttentionMask = new Int32Array(seqLength)
      dummyAttentionMask.fill(1) // All ones (attend to all tokens)

      // Run inference with array of inputs (order matches model.inputs)
      console.log(`    • Input IDs length: ${dummyInputIds.length}, type: ${dummyInputIds.constructor.name}`)
      console.log(`    • Attention mask length: ${dummyAttentionMask.length}, type: ${dummyAttentionMask.constructor.name}`)

      const startTime = Date.now()
      try {
        // TFLite expects array of inputs in order: [input_ids, attention_mask]
        const output = await this.model.run([dummyInputIds, dummyAttentionMask])
        const inferenceTime = Date.now() - startTime

        console.log(`    • Test inference: ${inferenceTime}ms`)
        console.log(`    • Output type: ${typeof output}`)
        console.log(`    • Output is array: ${Array.isArray(output)}`)
        console.log(`    • Output is object: ${output && typeof output === 'object'}`)

        // Check output exists
        if (!output) {
          throw new Error('Model returned null/undefined output')
        }

        // Output can be Float32Array, Array, or Object with data
        if (typeof output === 'object') {
          console.log(`    • Output keys:`, Object.keys(output))
          console.log(`    • Verification passed - model runs successfully`)
        }

        // Store initial inference time
        this.metrics.inferenceTime = inferenceTime
      } catch (runError) {
        console.error(`    ✗ Model run failed:`, runError)
        console.error(`    ✗ Error type: ${typeof runError}`)
        console.error(`    ✗ Error message: ${runError instanceof Error ? runError.message : String(runError)}`)
        throw runError
      }
    } catch (error) {
      throw new Error(`Model verification failed: ${error}`)
    }
  }

  /**
   * Get model status
   *
   * EXPLANATION:
   * Check if model is ready to use
   */
  public getStatus(): {
    initialized: boolean
    loading: boolean
    metrics: PerformanceMetrics
  } {
    return {
      initialized: this.isInitialized,
      loading: this.isLoading,
      metrics: this.metrics,
    }
  }

  /**
   * Get vocabulary
   *
   * EXPLANATION:
   * Access loaded vocabulary for tokenization
   */
  public getVocabulary(): TokenVocabulary {
    if (!this.vocabulary) {
      throw new Error('Vocabulary not loaded. Call initialize() first.')
    }
    return this.vocabulary
  }

  /**
   * Run inference
   *
   * EXPLANATION:
   * Execute the model with token IDs and attention mask
   * Returns logits [1, 64, 64001] from LM head (word predictions!)
   *
   * @param inputIds - Token IDs, shape [64]
   * @param attentionMask - Attention mask, shape [64]
   * @returns Model output (logits for each token in vocabulary)
   */
  public async runInference(
    inputIds: number[] | Int32Array,
    attentionMask: number[] | Int32Array
  ): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not loaded. Call initialize() first.')
    }

    if (!this.isInitialized) {
      throw new Error('Model not initialized. Call initialize() first.')
    }

    // Get actual model input length from model.inputs
    const modelSeqLength = this.model.inputs[0].shape[this.model.inputs[0].shape.length - 1]

    // Validate input length
    if (inputIds.length !== modelSeqLength) {
      throw new Error(`Input length must be ${modelSeqLength}, got ${inputIds.length}`)
    }

    if (attentionMask.length !== modelSeqLength) {
      throw new Error(`Attention mask length must be ${modelSeqLength}, got ${attentionMask.length}`)
    }

    // Convert to Int32Array if needed
    const inputIdsArray = inputIds instanceof Int32Array ? inputIds : new Int32Array(inputIds)
    const attentionMaskArray = attentionMask instanceof Int32Array ? attentionMask : new Int32Array(attentionMask)

    // Run inference and track time
    // Model expects array of inputs: [input_ids, attention_mask]
    const startTime = Date.now()
    const rawOutput = await this.model.run([inputIdsArray, attentionMaskArray])
    const inferenceTime = Date.now() - startTime

    console.log(`    • Raw output type: ${typeof rawOutput}`)
    console.log(`    • Raw output constructor: ${rawOutput?.constructor?.name}`)

    // Update metrics (rolling average)
    this.metrics.inferenceTime = (this.metrics.inferenceTime + inferenceTime) / 2

    // Handle different output formats
    // react-native-fast-tflite can return: Float32Array, Int8Array, or Object
    let output: Float32Array

    if (rawOutput instanceof Float32Array) {
      // Already Float32Array
      output = rawOutput
    } else if (rawOutput instanceof Int8Array) {
      // Quantized int8 output - convert to float32
      // Note: Proper dequantization needs scale/zero_point, but for now just cast
      output = new Float32Array(rawOutput)
      console.log(`    • Converted Int8Array to Float32Array`)
    } else if (typeof rawOutput === 'object' && rawOutput !== null) {
      // Object format (e.g., { "0": Int8Array })
      console.log(`    • Output is object with keys: ${Object.keys(rawOutput)}`)

      // Extract first output tensor
      const firstKey = Object.keys(rawOutput)[0]
      const tensorData = (rawOutput as any)[firstKey]

      if (tensorData instanceof Float32Array) {
        output = tensorData
      } else if (tensorData instanceof Int8Array) {
        // Convert int8 to float32
        output = new Float32Array(tensorData)
        console.log(`    • Converted Int8Array (from object) to Float32Array`)
      } else {
        throw new Error(`Unexpected tensor data type: ${typeof tensorData}`)
      }
    } else {
      throw new Error(`Unexpected output format: ${typeof rawOutput}`)
    }

    console.log(`    • Final output length: ${output.length}`)
    return output
  }

  /**
   * Release resources
   *
   * EXPLANATION:
   * Call this when you're done with the model
   * Frees memory (important on mobile!)
   *
   * WHY:
   * - Model uses ~150MB RAM
   * - If user closes the app, we should clean up
   * - Prevents memory leaks
   */
  public dispose(): void {
    if (this.model) {
      this.model.close()
      this.model = null
    }

    this.vocabulary = null
    this.isInitialized = false

    console.log('🗑️ PhoBERT model disposed')
  }

  /**
   * Get configuration
   *
   * EXPLANATION:
   * Access model config (maxLength, hiddenSize, etc.)
   */
  public getConfig(): PhoBERTConfig {
    return { ...this.config }
  }
}

// Export singleton instance getter
// EXPLANATION: Export a function, not the class
// This makes the API cleaner: getModelManager() instead of PhoBERTModelManager.getInstance()
export const getModelManager = () => PhoBERTModelManager.getInstance()
