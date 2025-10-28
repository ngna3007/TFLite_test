/**
 * PhoBERT Tokenizer for Mobile
 * =============================
 *
 * This module handles the complete tokenization pipeline:
 * 1. Vietnamese word segmentation
 * 2. Convert to token IDs
 * 3. Add special tokens (<s>, </s>, <mask>)
 * 4. Padding/truncation
 *
 * EXPLANATION OF TOKENIZATION PROCESS:
 * ====================================
 *
 * Step 1: Raw text
 * "Tôi là sinh viên"
 *
 * Step 2: Word segmentation
 * "tôi là sinh_viên"  (note underscore)
 *
 * Step 3: Split into tokens
 * ["tôi", "là", "sinh_viên"]
 *
 * Step 4: Add special tokens
 * ["<s>", "tôi", "là", "sinh_viên", "</s>"]
 *
 * Step 5: Convert to IDs
 * [0, 123, 456, 789, 2]  (numbers from vocab.json)
 *
 * Step 6: Pad to maxLength (128)
 * [0, 123, 456, 789, 2, 1, 1, 1, ...] (1 = padding)
 *
 * KNOWLEDGE SOURCES:
 * - PhoBERT paper: https://arxiv.org/abs/2003.00744
 * - Hugging Face tokenizers: https://huggingface.co/docs/tokenizers
 * - BERT tokenization: https://github.com/google-research/bert
 */

import type { SpecialTokens, TokenizedInput, TokenVocabulary } from '../tflite/types'
import { getSegmenter, VietnameseSegmenter } from './vietnamese-segmenter'

/**
 * PhoBERT Tokenizer
 *
 * RESPONSIBILITIES:
 * - Segment Vietnamese text
 * - Convert to token IDs
 * - Handle special tokens
 * - Create attention masks
 * - Pad/truncate to fixed length
 */
export class PhoBERTTokenizer {
  private segmenter: VietnameseSegmenter
  private vocab: Record<string, number>
  private reverseVocab: Record<number, string>
  private specialTokens: SpecialTokens
  private maxLength: number

  /**
   * Initialize tokenizer
   *
   * @param vocabulary - Loaded from vocab.json
   * @param maxLength - Maximum sequence length (default 128)
   */
  constructor(vocabulary: TokenVocabulary, maxLength: number = 128) {
    this.segmenter = getSegmenter()
    this.vocab = vocabulary.vocab
    this.reverseVocab = vocabulary.reverseVocab
    this.specialTokens = vocabulary.specialTokens
    this.maxLength = maxLength

    console.log(' PhoBERT tokenizer initialized')
    console.log(`   Vocabulary size: ${Object.keys(this.vocab).length}`)
    console.log(`   Max length: ${this.maxLength}`)
  }

  /**
   * Tokenize text for model input
   *
   * MAIN FUNCTION: Convert text to model input
   *
   * @param text - Raw Vietnamese text
   * @param addSpecialTokens - Add <s> and </s> (default true)
   * @returns Tokenized input ready for model
   *
   * EXAMPLE:
   * ```typescript
   * const tokenizer = new PhoBERTTokenizer(vocabulary)
   * const result = tokenizer.tokenize("Tôi là sinh viên")
   * // result.inputIds: [0, 123, 456, 789, 2, 1, 1, ...]
   * ```
   */
  tokenize(text: string, addSpecialTokens: boolean = true): TokenizedInput {
    // Step 1: Segment Vietnamese text
    // EXPLANATION: "tôi là sinh viên" → "tôi là sinh_viên"
    const segmented = this.segmenter.segment(text)

    // Step 2: Split into tokens
    // EXPLANATION: "tôi là sinh_viên" → ["tôi", "là", "sinh_viên"]
    const tokens = segmented.split(/\s+/).filter(t => t.length > 0)

    // Step 3: Add special tokens
    let finalTokens: string[]
    if (addSpecialTokens) {
      // EXPLANATION: BERT models need special tokens:
      // - <s>: Beginning of sequence
      // - </s>: End of sequence
      finalTokens = [
        this.specialTokens.bosToken,  // <s>
        ...tokens,
        this.specialTokens.eosToken,  // </s>
      ]
    } else {
      finalTokens = tokens
    }

    // Step 4: Convert to token IDs
    // EXPLANATION: Look up each token in vocabulary
    // Filter out any undefined tokens first
    const validTokens = finalTokens.filter(token => token !== undefined && token !== null)
    const tokenIds = validTokens.map(token => this.tokenToId(token))

    // Step 5: Create attention mask
    // EXPLANATION: 1 for real tokens, 0 for padding
    const attentionMask = new Array(tokenIds.length).fill(1)

    // Step 6: Pad or truncate to maxLength
    // EXPLANATION: Models need fixed-size input
    const { inputIds, attentionMask: paddedMask } = this.padOrTruncate(
      tokenIds,
      attentionMask
    )

    return {
      inputIds,
      attentionMask: paddedMask,
      tokens: finalTokens.slice(0, this.maxLength),
    }
  }

  /**
   * Tokenize with mask for word prediction
   *
   * AAC USE CASE: This is for autocomplete/word suggestion!
   *
   * @param text - Text to predict (may be incomplete word)
   * @param addMask - Whether to add mask token
   * @returns Tokenized input with mask position and typed prefix
   *
   * EXAMPLE:
   * ```typescript
   * const result = tokenizer.tokenizeForPrediction("Tôi đang Xi")
   * // REPLACES incomplete word with <mask>: "Tôi đang <mask>"
   * // Returns typedPrefix: "Xi" to filter predictions
   * ```
   */
  tokenizeForPrediction(text: string, addMask: boolean = true): TokenizedInput & { maskPosition: number; typedPrefix?: string; mode?: 'autocomplete' | 'next-word' } {
    let textWithMask = text
    let typedPrefix = ''
    let mode: 'autocomplete' | 'next-word' = 'next-word'

    if (addMask && !text.includes('<mask>')) {
      // SMART DETECTION: Check if user is typing a word or finished a word
      const endsWithSpace = text.endsWith(' ')

      if (endsWithSpace) {
        // MODE 1: NEXT-WORD PREDICTION
        // User typed "Xin " (with space) → predict what comes next
        // Keep everything, add <mask> at the end
        mode = 'next-word'
        textWithMask = text + this.specialTokens.maskToken
        console.log(' Mode: NEXT-WORD prediction')
      } else {
        // MODE 2: AUTOCOMPLETE
        // User typing "Xin" (no space) → complete the current word
        const words = text.trim().split(/\s+/)
        const lastWord = words[words.length - 1]

        if (lastWord && lastWord.length > 0) {
          mode = 'autocomplete'
          typedPrefix = lastWord.toLowerCase()

          // KEEP partial word as context, add <mask> after
          // This gives BERT a hint about what we're autocompleting
          // Example: "Xin" → "Xin <mask>" (model sees "Xin" context)
          // Example: "Tôi đang Xi" → "Tôi đang Xi <mask>"
          textWithMask = text.trim() + ' ' + this.specialTokens.maskToken
          console.log(` Mode: AUTOCOMPLETE (prefix: "${typedPrefix}")`)
        } else {
          // Empty input
          textWithMask = this.specialTokens.maskToken
        }
      }
    }

    // Tokenize normally
    const tokenized = this.tokenize(textWithMask)

    // Find mask position
    // EXPLANATION: We need to know WHERE the mask is to extract predictions
    const maskPosition = tokenized.inputIds.indexOf(this.specialTokens.maskTokenId)

    if (maskPosition === -1) {
      console.warn('⚠ No mask token found in tokenized input')
    }

    return {
      ...tokenized,
      maskPosition,
      typedPrefix: typedPrefix || undefined,
      mode,
    }
  }

  /**
   * Convert token to ID
   *
   * EXPLANATION:
   * Look up token in vocabulary
   * Use <unk> (unknown) token if not found
   *
   * @param token - Token string
   * @returns Token ID
   */
  private tokenToId(token: string): number {
    // Safety check
    if (!token || typeof token !== 'string') {
      console.warn(`⚠ Invalid token (${typeof token}): "${token}" → using <unk>`)
      return this.specialTokens.unkTokenId
    }

    // Try exact match first
    if (token in this.vocab) {
      return this.vocab[token]
    }

    // Try lowercase (vocabulary might be case-sensitive)
    const lowercase = token.toLowerCase()
    if (lowercase in this.vocab) {
      return this.vocab[lowercase]
    }

    // Not found, use unknown token
    console.warn(`⚠ Unknown token: "${token}" → using <unk>`)
    return this.specialTokens.unkTokenId
  }

  /**
   * Convert ID to token
   *
   * EXPLANATION:
   * Reverse operation - for decoding predictions
   *
   * @param id - Token ID
   * @returns Token string
   */
  idToToken(id: number): string {
    const token = this.reverseVocab[id]
    if (!token) {
      console.warn(`⚠ Unknown ID: ${id} → using <unk>`)
      return this.specialTokens.unkToken
    }
    return token
  }

  /**
   * Decode token IDs to text
   *
   * EXPLANATION:
   * Convert model output IDs back to readable text
   *
   * @param ids - Array of token IDs
   * @param skipSpecialTokens - Remove <s>, </s>, <pad>, etc.
   * @returns Decoded text
   *
   * EXAMPLE:
   * ```typescript
   * const text = tokenizer.decode([0, 123, 456, 2])
   * // "<s> Tôi là </s>"
   * ```
   */
  decode(ids: number[], skipSpecialTokens: boolean = true): string {
    // Convert IDs to tokens
    const tokens = ids.map(id => this.idToToken(id))

    // Filter special tokens if requested
    let filtered = tokens
    if (skipSpecialTokens) {
      const specialTokenStrings = new Set([
        this.specialTokens.bosToken,
        this.specialTokens.eosToken,
        this.specialTokens.padToken,
        this.specialTokens.unkToken,
      ])
      filtered = tokens.filter(t => !specialTokenStrings.has(t))
    }

    // Join tokens with spaces, replacing underscores
    // EXPLANATION: "sinh_viên" → "sinh viên" (for display)
    return filtered
      .join(' ')
      .replace(/_/g, ' ')  // Replace underscores with spaces
      .trim()
  }

  /**
   * Pad or truncate to maxLength
   *
   * EXPLANATION:
   * Models need fixed-size input
   * - Too short → add padding (pad_token_id)
   * - Too long → truncate from the end
   *
   * @param inputIds - Token IDs
   * @param attentionMask - Attention mask
   * @returns Padded/truncated arrays
   */
  private padOrTruncate(
    inputIds: number[],
    attentionMask: number[]
  ): { inputIds: number[]; attentionMask: number[] } {
    const length = inputIds.length

    if (length === this.maxLength) {
      // Perfect length, no change needed
      return { inputIds, attentionMask }
    }

    if (length < this.maxLength) {
      // Too short, add padding
      // EXPLANATION: Pad with pad_token_id until we reach maxLength
      const padLength = this.maxLength - length
      return {
        inputIds: [
          ...inputIds,
          ...Array(padLength).fill(this.specialTokens.padTokenId),
        ],
        attentionMask: [
          ...attentionMask,
          ...Array(padLength).fill(0),  // 0 = ignore padding
        ],
      }
    } else {
      // Too long, truncate
      // EXPLANATION: Keep first maxLength-1 tokens + EOS
      console.warn(`⚠ Input too long (${length}), truncating to ${this.maxLength}`)
      return {
        inputIds: [
          ...inputIds.slice(0, this.maxLength - 1),
          this.specialTokens.eosTokenId,  // Add EOS at the end
        ],
        attentionMask: Array(this.maxLength).fill(1),
      }
    }
  }

  /**
   * Batch tokenize multiple texts
   *
   * EXPLANATION:
   * Process multiple sentences at once
   * More efficient than one-by-one
   *
   * @param texts - Array of texts
   * @returns Array of tokenized inputs
   */
  tokenizeBatch(texts: string[]): TokenizedInput[] {
    return texts.map(text => this.tokenize(text))
  }

  /**
   * Get vocabulary size
   */
  getVocabSize(): number {
    return Object.keys(this.vocab).length
  }

  /**
   * Get special tokens
   */
  getSpecialTokens(): SpecialTokens {
    return { ...this.specialTokens }
  }

  /**
   * Get max length
   */
  getMaxLength(): number {
    return this.maxLength
  }
}

/**
 * Create tokenizer from model manager
 *
 * HELPER FUNCTION: Easy way to create tokenizer
 *
 * @param vocabulary - From model manager
 * @param maxLength - Max sequence length
 * @returns Initialized tokenizer
 *
 * USAGE:
 * ```typescript
 * import { getModelManager } from '../tflite/modelLoader'
 * import { createTokenizer } from '../tokenizer/phobert-tokenizer'
 *
 * const modelManager = getModelManager()
 * await modelManager.initialize()
 *
 * const tokenizer = createTokenizer(
 *   modelManager.getVocabulary(),
 *   128
 * )
 * ```
 */
export function createTokenizer(
  vocabulary: TokenVocabulary,
  maxLength: number = 128
): PhoBERTTokenizer {
  return new PhoBERTTokenizer(vocabulary, maxLength)
}

/**
 * USAGE EXAMPLES:
 * ==============
 *
 * Example 1: Basic tokenization
 * ```typescript
 * const tokenized = tokenizer.tokenize("Tôi là sinh viên")
 * console.log(tokenized.inputIds)  // [0, 123, 456, 789, 2, 1, 1, ...]
 * console.log(tokenized.tokens)    // ["<s>", "tôi", "là", "sinh_viên", "</s>"]
 * ```
 *
 * Example 2: Word prediction (AAC)
 * ```typescript
 * const result = tokenizer.tokenizeForPrediction("Tôi đang")
 * // Automatically adds <mask>: "Tôi đang <mask>"
 * console.log(result.maskPosition)  // Position where <mask> is
 * ```
 *
 * Example 3: Decode predictions
 * ```typescript
 * const predictedIds = [123, 456, 789]
 * const text = tokenizer.decode(predictedIds)
 * console.log(text)  // "tôi là sinh viên"
 * ```
 *
 * Example 4: Batch processing
 * ```typescript
 * const texts = ["Xin chào", "Cảm ơn", "Tạm biệt"]
 * const tokenized = tokenizer.tokenizeBatch(texts)
 * // Returns array of 3 tokenized inputs
 * ```
 */
