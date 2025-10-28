/**
 * Word Prediction Engine for AAC
 * ===============================
 *
 * This is the heart of the AAC application!
 * It combines all components to predict next words.
 *
 * FLOW:
 * 1. User types: "Tôi đang"
 * 2. Segmenter: "tôi đang"
 * 3. Tokenizer: Add <mask>, convert to IDs
 * 4. Model: Run PhoBERT inference
 * 5. Decoder: Extract top-K word predictions
 * 6. Display: Show suggestions to user
 *
 * KNOWLEDGE SOURCES:
 * - BERT Masked Language Modeling: https://arxiv.org/abs/1810.04805
 * - PhoBERT paper: https://arxiv.org/abs/2003.00744
 */

import { getModelManager, PhoBERTModelManager } from '../tflite/modelLoader'
import type { WordPrediction } from '../tflite/types'
import { createTokenizer, PhoBERTTokenizer } from '../tokenizer/phobert-tokenizer'
import { getTopK, softmax } from './prediction-utils'

/**
 * Word Predictor
 *
 * MAIN CLASS: Handles word prediction for AAC
 */
export class WordPredictor {
  private modelManager: PhoBERTModelManager
  private tokenizer: PhoBERTTokenizer | null = null
  private isReady = false

  constructor() {
    this.modelManager = getModelManager()
    console.log('WordPredictor created')
  }

  /**
   * Initialize the predictor
   *
   * EXPLANATION:
   * Load model and tokenizer
   * Call this when app starts
   *
   * TIME: 2-5 seconds on first load
   */
  async initialize(): Promise<void> {
    if (this.isReady) {
      console.log('✓ WordPredictor already initialized')
      return
    }

    try {
      console.log('Initializing WordPredictor...')

      // Load model
      await this.modelManager.initialize()

      // Create tokenizer
      const vocabulary = this.modelManager.getVocabulary()
      this.tokenizer = createTokenizer(vocabulary, 64)

      this.isReady = true
      console.log('WordPredictor ready!')
    } catch (error) {
      console.error('WordPredictor initialization failed:', error)
      throw error
    }
  }

  /**
   * Predict next words
   *
   * MAIN FUNCTION FOR AAC!
   *
   * @param text - User's input text
   * @param topK - Number of suggestions (default 5)
   * @returns Array of word predictions
   *
   * EXAMPLE:
   * ```typescript
   * const predictions = await predictor.predictNextWords("Tôi đang", 5)
   * // Returns: ["học", "ăn", "ngủ", "làm_việc", "chơi"]
   * ```
   */
  async predictNextWords(text: string, topK: number = 5): Promise<WordPrediction[]> {
    if (!this.isReady || !this.tokenizer) {
      throw new Error('WordPredictor not initialized. Call initialize() first.')
    }

    const startTime = Date.now()

    try {
      // STEP 1: Tokenize with <mask>
      // EXPLANATION: "Xin" → "<mask>" (replace incomplete word)
      const tokenized = this.tokenizer.tokenizeForPrediction(text, true)

      if (tokenized.maskPosition === -1) {
        throw new Error('Failed to add mask token')
      }

      console.log(` Tokenized: ${tokenized.tokens.slice(0, 10).join(' ')}`)
      console.log(` Mask position: ${tokenized.maskPosition}`)
      console.log(` Mode: ${tokenized.mode?.toUpperCase()}`)
      if (tokenized.typedPrefix) {
        console.log(` Typed prefix: "${tokenized.typedPrefix}"`)
      }

      // STEP 2: Run model inference
      // EXPLANATION: Get logits from PhoBERT (with LM head!)
      console.log(` Running inference...`)
      const output = await this.modelManager.runInference(tokenized.inputIds, tokenized.attentionMask)
      console.log(` Inference complete (${Date.now() - startTime}ms)`)

      // STEP 3: Extract predictions at mask position
      // EXPLANATION: Extract logits, apply softmax, get top-K words
      const predictions = this.extractPredictions(
        output,
        tokenized.maskPosition,
        topK,
        tokenized.typedPrefix,
        tokenized.mode
      )

      console.log(` Predictions: ${predictions.map(p => p.word).join(', ')}`)

      return predictions
    } catch (error) {
      console.error(' Prediction failed:', error)
      throw error
    }
  }

  /**
   * Extract word predictions from model output
   *
   * EXPLANATION:
   * The new model (with LM head) outputs logits [1, 64, 64001]
   * We need to:
   * 1. Extract logits at mask position [64001]
   * 2. Apply softmax to get probabilities
   * 3. Get top-K highest probabilities
   * 4. Map token IDs to words
   *
   * THIS IS THE REAL AI BRAIN! 🧠
   */
  private extractPredictions(
    output: Float32Array,
    maskPosition: number,
    topK: number,
    typedPrefix?: string,
    mode?: 'autocomplete' | 'next-word'
  ): WordPrediction[] {
    if (!this.tokenizer) {
      throw new Error('Tokenizer not initialized')
    }

    // Extract logits at mask position
    // EXPLANATION: Output shape is [1, 64, 64001] flattened to [4,096,064]
    // We need to extract the 64001-dim vector at maskPosition
    const vocabSize = 64001
    const maskLogitsStart = maskPosition * vocabSize
    const maskLogits = output.slice(maskLogitsStart, maskLogitsStart + vocabSize)

    console.log(`Mask logits shape: ${maskLogits.length}`)

    // Apply softmax to convert logits to probabilities
    const probs = softmax(maskLogits)
    console.log(`Softmax applied`)

    // Get vocabulary to check special tokens
    const vocab = this.modelManager.getVocabulary()
    const specialTokenIds = new Set([
      vocab.specialTokens.maskTokenId,
      vocab.specialTokens.padTokenId,
      vocab.specialTokens.unkTokenId,
      vocab.specialTokens.bosTokenId,
      vocab.specialTokens.eosTokenId,
    ])

    // Get top predictions, filtering out special tokens
    // AUTOCOMPLETE needs MORE candidates (deep search for prefix matches)
    // NEXT-WORD needs fewer (just contextual predictions)
    const candidateCount = mode === 'autocomplete' ? topK * 100 : topK * 10
    const topPredictions = getTopK(probs, candidateCount)
    console.log(`✓ Top-${candidateCount} extracted (mode: ${mode})`)

    // Filter and convert to words
    const predictions: WordPrediction[] = []
    let rank = 1
    let debugCount = 0

    for (const pred of topPredictions) {
      // Skip special tokens
      if (specialTokenIds.has(pred.index)) {
        continue
      }

      let word = this.tokenizer!.idToToken(pred.index)

      // Debug: Log first 10 candidates before filtering
      if (debugCount < 10) {
        console.log(`  [${debugCount + 1}] Candidate: "${word}" (score: ${pred.value.toFixed(4)})`)
        debugCount++
      }

      // Skip BPE continuation tokens (@@)
      if (word.includes('@@')) {
        continue
      }

      // Skip if token contains punctuation (dots, quotes, etc)
      if (/[.,!?;:'"`…\-\/\\]/.test(word)) {
        continue
      }

      // Skip words that are just underscores, special characters, or numbers
      if (/^[_@#\d\s]+$/.test(word)) {
        continue
      }

      // Skip if word starts with special characters
      if (/^[<>(){}[\]]/.test(word)) {
        continue
      }

      // Clean up BPE formatting:
      // Remove leading underscore (indicates word boundary in BPE)
      word = word.replace(/^_/, '')

      // Replace underscores with spaces for multi-word tokens
      word = word.replace(/_/g, ' ')

      // Skip if empty after cleanup
      if (word.length < 2) {
        continue
      }

      // AUTOCOMPLETE MODE: Only suggest SINGLE words, not phrases
      if (mode === 'autocomplete') {
        // Skip multi-word suggestions (contains spaces)
        // Example: "xin chào" is TWO words, skip it!
        if (word.includes(' ')) {
          continue
        }

        // Apply prefix filtering
        if (typedPrefix && typedPrefix.length > 0) {
          const wordLower = word.toLowerCase()
          // Check if word starts with the typed prefix
          if (!wordLower.startsWith(typedPrefix)) {
            continue
          }
        }
      }

      predictions.push({
        word,
        tokenId: pred.index,
        score: pred.value,
        rank: rank++,
      })

      // Stop once we have enough predictions
      if (predictions.length >= topK) {
        break
      }
    }

    return predictions
  }


  /**
   * Get predictor status
   */
  getStatus(): { ready: boolean; metrics: any } {
    return {
      ready: this.isReady,
      metrics: this.modelManager.getStatus().metrics,
    }
  }

  /**
   * Dispose resources
   */
  dispose(): void {
    this.modelManager.dispose()
    this.tokenizer = null
    this.isReady = false
    console.log('🗑️ WordPredictor disposed')
  }
}

/**
 * Singleton instance
 */
let predictorInstance: WordPredictor | null = null

/**
 * Get word predictor instance
 *
 * USAGE:
 * ```typescript
 * import { getPredictor } from './lib/inference/word-predictor'
 *
 * const predictor = getPredictor()
 * await predictor.initialize()
 * const predictions = await predictor.predictNextWords("Tôi đang")
 * ```
 */
export function getPredictor(): WordPredictor {
  if (!predictorInstance) {
    predictorInstance = new WordPredictor()
  }
  return predictorInstance
}

/**
 * This predictor now uses the full PhoBERT model WITH Language Model Head.
 *
 * Model details:
 * - Input: [1, 64] token IDs and attention mask (int32)
 * - Output: [1, 64, 64001] logits (float32)
 * - Size: 178.7 MB (quantized INT8)
 *
 * The model provides REAL AI predictions based on context!
 */
