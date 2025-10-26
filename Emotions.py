from PyPDF2 import PdfReader
import streamlit as st
import os
from dotenv import load_dotenv
import asyncio
import edge_tts
from googletrans import Translator
import google.generativeai as genai

# --- Load Gemini API Key ---
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-pro")

translator = Translator()

# --- Language Dictionary ---
languages = {
    'English': 'en',
    'Hindi': 'hi',
    'Gujarati': 'gu',
    'Kannada': 'kn',
    'Sindhi': 'sd',
    'Marathi': 'mr',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Italian': 'it',
}

# --- EdgeTTS Voice Mapping ---
voice_map = {
    'en': 'en-US-AriaNeural',
    'hi': 'hi-IN-SwaraNeural',
    'mr': 'mr-IN-AarohiNeural',
    'es': 'es-ES-ElviraNeural',
    'fr': 'fr-FR-DeniseNeural',
    'de': 'de-DE-KatjaNeural',
    'it': 'it-IT-ElsaNeural',
    'gu': 'gu-IN-DhwaniNeural',
    'kn': 'kn-IN-SapnaNeural',
    'sd': 'hi-IN-SwaraNeural',  # fallback
}

# --- Extract Text from PDF ---
def parse_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ''
    for page in reader.pages:
        text += page.extract_text()
    return text

# --- Summarize Text using Gemini ---
def get_summary_with_gemini(text):
    prompt = f"""
    Summarize the following text in a clear, emotionally accurate, and concise way.
    Focus only on important points and maintain the emotional tone of the original content.
    Text:
    {text}
    """
    response = model.generate_content(prompt)
    return response.text.strip()

# --- Detect Emotion using Gemini ---
def detect_emotion(text):
    emotion_prompt = f"""
    Analyze the emotional tone of the following text and output only one style word from:
    ['cheerful', 'sad', 'angry', 'excited', 'empathetic', 'calm', 'hopeful', 'depressed'].
    Text: {text}
    """
    response = model.generate_content(emotion_prompt)
    emotion = response.text.strip().lower()

    valid_emotions = ['cheerful', 'sad', 'angry', 'excited', 'empathetic', 'calm', 'hopeful', 'depressed']
    return emotion if emotion in valid_emotions else 'calm'

# --- Generate Emotional Audio with Edge TTS ---
def emotion_to_prosody(emotion):
    """Map emotion to SSML prosody settings."""
    prosody_map = {
        "cheerful":  {"rate": "+8%",  "pitch": "+10%"},
        "sad":        {"rate": "-10%", "pitch": "-8%"},
        "angry":      {"rate": "+15%", "pitch": "+15%"},
        "excited":    {"rate": "+10%", "pitch": "+12%"},
        "empathetic": {"rate": "-3%",  "pitch": "+4%"},
        "calm":       {"rate": "-5%",  "pitch": "-2%"},
        "hopeful":    {"rate": "+3%",  "pitch": "+6%"},
        "depressed":  {"rate": "-15%", "pitch": "-12%"},
    }
    return prosody_map.get(emotion, {"rate": "0%", "pitch": "0%"})

# --- Asynchronous speech synthesis ---
async def synthesize_speech(content, lang_code, emotion="calm", output_path="voice.mp3"):
    """Generate emotional, natural speech with SSML and EdgeTTS."""
    voice = voice_map.get(lang_code, "en-US-JennyNeural")
    prosody = emotion_to_prosody(emotion)

    ssml_text = f"""
    <speak version="1.0" xml:lang="{lang_code}">
        <voice name="{voice}">
            <prosody rate="{prosody['rate']}" pitch="{prosody['pitch']}">
                {content}
            </prosody>
        </voice>
    </speak>
    """

    communicate = edge_tts.Communicate(ssml_text, voice=voice)
    await communicate.save(output_path)
    return output_path

# --- Run the async function synchronously ---
def get_audio_sync(content, lang_code, emotion="calm"):
    """Run async speech synthesis synchronously."""
    return asyncio.run(synthesize_speech(content, lang_code, emotion))

# --- Streamlit UI ---
def main():
    st.set_page_config(page_title='Emotion-Aware Summarizer', layout='wide', page_icon='🎭')
    st.title('🎭 Emotion-Aware Multilingual PDF Summarizer')

    cols = st.columns(2)
    uploaded_file = cols[0].file_uploader('📄 Upload a PDF file', type=['pdf'])
    language = cols[1].selectbox('🌐 Select language', list(languages.keys()))
    selected_language = languages[language]

    if 'summary' not in st.session_state:
        st.session_state.summary = ''
    if 'emotion' not in st.session_state:
        st.session_state.emotion = 'calm'
    if 'audio_file' not in st.session_state:
        st.session_state.audio_file = None

    if st.button('✨ Summarize'):
        if uploaded_file is None:
            st.error('Please upload a PDF first.')
            return

        with st.spinner('📖 Extracting text...'):
            text = parse_pdf(uploaded_file)

        with st.spinner('🧠 Summarizing with Gemini...'):
            summary = get_summary_with_gemini(text)

        with st.spinner('💭 Detecting emotional tone...'):
            emotion = detect_emotion(summary)

        st.session_state.summary = summary
        st.session_state.emotion = emotion

    summary = st.session_state.summary
    emotion = st.session_state.emotion

    st.subheader('📝 Summary')
    if summary:
        if selected_language != 'en':
            summary = translator.translate(summary, src='en', dest=selected_language).text

        st.write(summary)
        st.info(f"🎵 Detected Emotion: **{emotion.capitalize()}**")

        if st.button("🔊 Generate Emotional Audio"):
            with st.spinner(f"Generating {emotion} voice..."):
                try:
                    audio_path = get_audio_sync(summary, selected_language, emotion)
                    st.session_state.audio_file = audio_path
                except Exception as e:
                    st.error(f"Audio generation failed: {e}")

    if st.session_state.audio_file:
        st.audio(st.session_state.audio_file)

if __name__ == '__main__':
    main()
