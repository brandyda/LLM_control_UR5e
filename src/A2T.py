from transformers import pipeline
def audio2txt(filepath):
    transcriber = pipeline("automatic-speech-recognition", "./openai-mirror/whisper-tiny")
    result = transcriber(filepath)
    return result['text'].strip()