/**
 * Simple AAC Test Screen
 * ======================
 *
 * SIMPLE VERSION FOR TESTING:
 * - Test model loading
 * - Test word prediction
 * - Basic UI without fancy styling
 *
 * Once this works, we'll move to Sayvie with full design
 */

import { ThemedText } from '@/components/themed-text'
import { ThemedView } from '@/components/themed-view'
import React, { useEffect, useState } from 'react'
import {
  ActivityIndicator,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native'

// EXPLANATION: Import our PhoBERT predictor
// This is what we built in previous steps
import { getPredictor } from '@/lib/inference/word-predictor'
import type { WordPrediction } from '@/lib/tflite/types'

export default function TestAACScreen() {
  // State for user input
  const [text, setText] = useState('')

  // State for predictions
  const [predictions, setPredictions] = useState<WordPrediction[]>([])

  // State for loading/initialization
  const [isLoading, setIsLoading] = useState(true)
  const [isReady, setIsReady] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // State for prediction status
  const [isPredicting, setIsPredicting] = useState(false)

  /**
   * Initialize on mount
   *
   * EXPLANATION:
   * This runs once when the component loads
   * It initializes the PhoBERT model
   */
  useEffect(() => {
    console.log('Starting initialization...')
    initPredictor()
  }, [])

  /**
   * Initialize the predictor
   *
   * WHAT THIS DOES:
   * 1. Gets predictor instance
   * 2. Calls initialize() to load model
   * 3. Updates UI state based on success/failure
   */
  const initPredictor = async () => {
    try {
      setIsLoading(true)
      setError(null)

      console.log(' Getting predictor...')
      const predictor = getPredictor()

      console.log(' Initializing (this may take 2-5 seconds)...')
      await predictor.initialize()

      console.log(' Predictor ready!')
      setIsReady(true)
    } catch (err: any) {
      console.error(' Init failed:', err)
      setError(err.message || 'Failed to load model')
    } finally {
      setIsLoading(false)
    }
  }

  /**
   * Handle text change and predict
   *
   * EXPLANATION:
   * When user types, we call PhoBERT to predict next words
   */
  const handleTextChange = async (newText: string) => {
    setText(newText)

    // Don't predict if empty or not ready
    if (!isReady || newText.trim().length === 0) {
      setPredictions([])
      return
    }

    try {
      setIsPredicting(true)
      console.log(` Predicting for: "${newText}"`)

      const predictor = getPredictor()
      const results = await predictor.predictNextWords(newText, 5)

      console.log(` Got ${results.length} predictions`)
      setPredictions(results)
    } catch (err) {
      console.error(' Prediction failed:', err)
      setPredictions([])
    } finally {
      setIsPredicting(false)
    }
  }

  /**
   * Handle word selection
   *
   * EXPLANATION:
   * When user taps a suggestion, add it to text
   */
  const selectWord = (word: string) => {
    const newText = text.trim() + ' ' + word
    setText(newText)
    setPredictions([]) // Clear after selection
  }

  /**
   * Loading screen
   */
  if (isLoading) {
    return (
      <ThemedView style={styles.container}>
        <View style={styles.center}>
          <ActivityIndicator size="large" color="#007AFF" />
          <Text style={styles.loadingText}>Loading PhoBERT Model...</Text>
          <Text style={styles.subText}>This may take a few seconds</Text>
        </View>
      </ThemedView>
    )
  }

  /**
   * Error screen
   */
  if (error) {
    return (
      <ThemedView style={styles.container}>
        <View style={styles.center}>
          <Text style={styles.errorTitle}>❌ Error</Text>
          <Text style={styles.errorText}>{error}</Text>
          <Text style={styles.subText}>
            Make sure you:
            {'\n'}1. Ran python-conversion/convert_phobert_to_tflite.py
            {'\n'}2. Copied files to assets/models/
          </Text>
          <TouchableOpacity style={styles.button} onPress={initPredictor}>
            <Text style={styles.buttonText}>Retry</Text>
          </TouchableOpacity>
        </View>
      </ThemedView>
    )
  }

  /**
   * Main UI
   */
  return (
    <ThemedView style={styles.container}>
      <ScrollView contentContainerStyle={styles.content}>
        {/* Header */}
        <ThemedText type="title" style={styles.title}>
          AAC Test
        </ThemedText>
        <Text style={styles.subtitle}>
          PhoBERT Word Prediction Test
        </Text>

        {/* Status */}
        <View style={styles.status}>
          <View style={[styles.dot, isReady && styles.dotGreen]} />
          <Text style={styles.statusText}>
            {isReady ? 'Model Ready' : 'Loading...'}
          </Text>
        </View>

        {/* Text Input */}
        <View style={styles.inputBox}>
          <Text style={styles.label}>Type Vietnamese Text:</Text>
          <TextInput
            style={styles.input}
            value={text}
            onChangeText={handleTextChange}
            placeholder="Nhập văn bản..."
            placeholderTextColor="#999"
            multiline
          />
          <Text style={styles.charCount}>{text.length} characters</Text>
        </View>

        {/* Predictions */}
        {isPredicting && (
          <View style={styles.predictingBox}>
            <ActivityIndicator size="small" color="#007AFF" />
            <Text style={styles.predictingText}>Predicting...</Text>
          </View>
        )}

        {predictions.length > 0 && (
          <View style={styles.predictionsBox}>
            <Text style={styles.label}>Word Suggestions:</Text>
            {predictions.map((pred, idx) => (
              <TouchableOpacity
                key={idx}
                style={styles.predictionButton}
                onPress={() => selectWord(pred.word)}
              >
                <Text style={styles.predictionText}>{pred.word}</Text>
                <Text style={styles.predictionScore}>
                  {Math.round(pred.score * 100)}%
                </Text>
              </TouchableOpacity>
            ))}
          </View>
        )}

        {/* Instructions */}
        <View style={styles.instructions}>
          <ThemedText type="subtitle">How to Test:</ThemedText>
          <Text style={styles.instructionText}>
            1. Type Vietnamese text above
            {'\n'}2. AI will suggest next words
            {'\n'}3. Tap suggestions to add them
            {'\n'}
            {'\n'}NOTE: Currently using placeholder predictions
            {'\n'}(Model needs LM head for real predictions)
          </Text>
        </View>

        {/* Debug Info */}
        <View style={styles.debug}>
          <Text style={styles.debugTitle}>Debug Info:</Text>
          <Text style={styles.debugText}>
            Model Ready: {isReady ? '✓' : '✗'}
            {'\n'}Predicting: {isPredicting ? 'Yes' : 'No'}
            {'\n'}Predictions: {predictions.length}
            {'\n'}Text Length: {text.length}
          </Text>
        </View>
      </ScrollView>
    </ThemedView>
  )
}

/**
 * Styles
 *
 * SIMPLE STYLING FOR TESTING
 * We'll make it prettier in Sayvie later
 */
const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  content: {
    padding: 20,
  },
  center: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  title: {
    marginBottom: 8,
  },
  subtitle: {
    fontSize: 14,
    color: '#666',
    marginBottom: 20,
  },
  status: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    backgroundColor: '#f5f5f5',
    borderRadius: 8,
    marginBottom: 20,
  },
  dot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: '#999',
    marginRight: 8,
  },
  dotGreen: {
    backgroundColor: '#34C759',
  },
  statusText: {
    fontSize: 14,
    color: '#333',
  },
  inputBox: {
    backgroundColor: '#fff',
    padding: 16,
    borderRadius: 8,
    marginBottom: 20,
    borderWidth: 1,
    borderColor: '#ddd',
  },
  label: {
    fontSize: 14,
    fontWeight: '600',
    marginBottom: 8,
    color: '#333',
  },
  input: {
    fontSize: 16,
    minHeight: 100,
    textAlignVertical: 'top',
    color: '#000',
  },
  charCount: {
    fontSize: 12,
    color: '#666',
    marginTop: 8,
  },
  predictingBox: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    backgroundColor: '#e3f2fd',
    borderRadius: 8,
    marginBottom: 12,
  },
  predictingText: {
    marginLeft: 8,
    fontSize: 14,
    color: '#1976d2',
  },
  predictionsBox: {
    backgroundColor: '#f9f9f9',
    padding: 16,
    borderRadius: 8,
    marginBottom: 20,
  },
  predictionButton: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    backgroundColor: '#007AFF',
    padding: 14,
    borderRadius: 8,
    marginBottom: 8,
  },
  predictionText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
  predictionScore: {
    color: '#fff',
    fontSize: 12,
    opacity: 0.8,
  },
  instructions: {
    padding: 16,
    backgroundColor: '#f0f0f0',
    borderRadius: 8,
    marginBottom: 20,
  },
  instructionText: {
    fontSize: 13,
    color: '#555',
    lineHeight: 20,
    marginTop: 8,
  },
  debug: {
    padding: 16,
    backgroundColor: '#fff3cd',
    borderRadius: 8,
    marginBottom: 20,
  },
  debugTitle: {
    fontSize: 14,
    fontWeight: '600',
    marginBottom: 8,
    color: '#856404',
  },
  debugText: {
    fontSize: 12,
    color: '#856404',
    fontFamily: 'monospace',
  },
  loadingText: {
    fontSize: 18,
    fontWeight: '600',
    marginTop: 16,
    color: '#333',
  },
  subText: {
    fontSize: 14,
    color: '#666',
    marginTop: 8,
    textAlign: 'center',
  },
  errorTitle: {
    fontSize: 24,
    fontWeight: '600',
    marginBottom: 12,
    color: '#ff3b30',
  },
  errorText: {
    fontSize: 14,
    color: '#666',
    textAlign: 'center',
    marginBottom: 16,
  },
  button: {
    backgroundColor: '#007AFF',
    paddingHorizontal: 24,
    paddingVertical: 12,
    borderRadius: 8,
    marginTop: 16,
  },
  buttonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
})
