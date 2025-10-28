/**
 * Prediction Utilities
 * ====================
 *
 * Helper functions for processing model outputs:
 * - Softmax: Convert logits to probabilities
 * - Top-K: Get highest probability predictions
 */

/**
 * Apply softmax to logits
 *
 * EXPLANATION:
 * Converts raw model outputs (logits) to probabilities that sum to 1.0
 *
 * Formula: softmax(x_i) = exp(x_i) / sum(exp(x_j))
 *
 * @param logits - Raw model outputs
 * @returns Probabilities (0-1)
 */
export function softmax(logits: Float32Array | number[]): Float32Array {
  // Find max for numerical stability
  // EXPLANATION: Prevent overflow by subtracting max before exp()
  let max = -Infinity
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i]
  }

  // Compute exp(logit - max)
  const exps = new Float32Array(logits.length)
  let sum = 0
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - max)
    sum += exps[i]
  }

  // Normalize
  for (let i = 0; i < exps.length; i++) {
    exps[i] /= sum
  }

  return exps
}

/**
 * Get top-K indices from array
 *
 * EXPLANATION:
 * Finds the K highest values and returns their indices
 *
 * @param values - Array of numbers
 * @param k - Number of top values to return
 * @returns Indices of top-K values, sorted by value (highest first)
 */
export function getTopKIndices(values: Float32Array | number[], k: number): number[] {
  // Create array of [index, value] pairs
  const indexed = Array.from(values).map((value, index) => ({ index, value }))

  // Sort by value (descending)
  indexed.sort((a, b) => b.value - a.value)

  // Return top-K indices
  return indexed.slice(0, k).map(item => item.index)
}

/**
 * Get top-K values with indices
 *
 * @param values - Array of numbers
 * @param k - Number of top values to return
 * @returns Array of {index, value} sorted by value (highest first)
 */
export function getTopK(
  values: Float32Array | number[],
  k: number
): Array<{ index: number; value: number }> {
  // Create array of [index, value] pairs
  const indexed = Array.from(values).map((value, index) => ({ index, value }))

  // Sort by value (descending)
  indexed.sort((a, b) => b.value - a.value)

  // Return top-K
  return indexed.slice(0, k)
}
