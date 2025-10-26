from PyPDF2 import PdfReader
import streamlit as st
import os
from dotenv import load_dotenv
from googletrans import Translator
from gtts import gTTS
import google.generativeai as genai
import edge_tts
import asyncio

# --- Load Gemini API Key ---
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
# print("Gemini key loaded:", os.getenv("GEMINI_API_KEY"))

# --- Initialize Gemini model ---
model = genai.GenerativeModel("gemini-2.5-pro")

# --- Language dictionary ---
translator = Translator()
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

# --- Extract text from PDF ---
def parse_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ''
    for page in reader.pages:
        text += page.extract_text()
    return text

# --- Gemini-based summarization ---
def get_summary_with_gemini(text):
    prompt = f"""
    Summarize the following text in a clear, concise, and accurate way.
    Focus only on important points and remove unnecessary details.
    Text:
    {text}
    """
    response = model.generate_content(prompt)
    return response.text.strip()

# --- Convert text to speech ---
async def synthesize_speech(content, language_code):
    # ✅ Correct full voice names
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
        'sd': 'hi-IN-SwaraNeural'  # fallback for Sindhi
    }

    voice = voice_map.get(language_code, 'en-US-AriaNeural')
    output_file = "voice.mp3"

    communicate = edge_tts.Communicate(text=content, voice=voice)
    await communicate.save(output_file)
    return output_file

def get_audio_sync(content, lang_code):
    return asyncio.run(synthesize_speech(content, lang_code))

# --- Streamlit UI ---
def main():
    st.set_page_config(
        page_title='Text Summarizer',
        initial_sidebar_state='collapsed',
        layout='wide',
        page_icon='📄'
    )
    st.title('MultiLingual PDF Summarizer')
    
    cols = st.columns(2)
    uploaded_file = cols[0].file_uploader('Upload a PDF file', type=['pdf'])
    language = cols[1].selectbox('Select language', list(languages.keys()))
    selected_language = languages[language]
    
    if 'summary' not in st.session_state:
        st.session_state.summary = ''
    if 'audio_file' not in st.session_state:
        st.session_state.audio_file = None
    
    if st.button('Summarize'):
        if uploaded_file is None:
            st.error('Please upload a file first.')
            return
        
        with st.spinner('Extracting text from PDF...'):
            text = parse_pdf(uploaded_file)
        with st.spinner('Summarizing ...'):
            summary = get_summary_with_gemini(text)
        
        st.session_state.summary = summary
    
    st.subheader('Summary')
    summary = st.session_state.summary
    if summary:
        if selected_language != 'en':
            summary = translator.translate(summary, src='en', dest=selected_language).text
        st.write(summary)
        
        if st.button("Generate Audio"):
            with st.spinner("Generating lifelike audio..."):
                audio_path = get_audio_sync(summary, selected_language)
                st.session_state.audio_file = audio_path

    
    if st.session_state.audio_file:
        st.audio(st.session_state.audio_file)

if __name__ == '__main__':
    main()
