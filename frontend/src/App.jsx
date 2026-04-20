import { useState } from 'react'
import './index.css'

function App() {
  const [englishText, setEnglishText] = useState('')
  const [hindiText, setHindiText] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  const handleTranslate = async () => {
    if (!englishText.trim()) return
    
    setIsLoading(true)
    try {
      const response = await fetch('http://localhost:8000/translate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: englishText }),
      })
      
      const data = await response.json()
      setHindiText(data.hindi)
    } catch (error) {
      console.error('Translation failed:', error)
      setHindiText('An error occurred. Make sure API is running.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <>
      <div className="blob blob-1"></div>
      <div className="blob blob-2"></div>
      
      <div className="container">
        <div className="glass-panel">
          <h1>English to Hindi Translation</h1>
          
          <div className="translation-grid">
            <div className="box">
              <label>English</label>
              <textarea
                value={englishText}
                onChange={(e) => setEnglishText(e.target.value)}
                placeholder="Enter text to translate..."
                spellCheck="false"
              />
            </div>
            
            <div className="box">
              <label>Hindi (Devanagari)</label>
              <textarea
                value={hindiText}
                readOnly
                placeholder="अनुवाद यहाँ दिखाई देगा..."
                className={isLoading ? 'loading-text' : ''}
              />
            </div>
          </div>
          
          <button 
            className="btn-translate" 
            onClick={handleTranslate}
            disabled={isLoading || !englishText.trim()}
          >
            {isLoading ? (
              <>
                <div className="spinner"></div> Translating...
              </>
            ) : (
              'Translate Now'
            )}
          </button>
        </div>
      </div>
    </>
  )
}

export default App
