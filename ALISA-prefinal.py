import whisper
from fuzzywuzzy import fuzz
from phonemizer import phonemize
import torch
import torchaudio
import os
import warnings
import logging
from difflib import SequenceMatcher
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pydub import AudioSegment

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# -------------------- SUPPRESS TRANSFORMERS & TORCH WARNINGS --------------------
import transformers
transformers.logging.set_verbosity_error()
torch._C._log_api_usage_once = lambda *args, **kwargs: None

# -------------------- CONFIG --------------------

# expected_sentence = "I went to school this morning."
# audio_file = "audios/iskool.mp3"

expected_sentence = "I was driving my car this evening."
audio_file = "audios/car.mp3"

# -------------------- FILE CHECK --------------------
print(f"Looking for: {audio_file} in {os.getcwd()}")
if not os.path.exists(audio_file):
    print("❌ File not found.")
    exit()
else:
    print("✅ File found.")

# -------------------- AUDIO CONVERSION --------------------
def ensure_wav(audio_path):
    base, ext = os.path.splitext(audio_path)
    wav_path = base + ".wav"
    if ext.lower() == ".wav" and os.path.exists(audio_path):
        print("✅ Audio already in WAV format")
        return audio_path
    print(f"🔄 Converting {audio_path} → {wav_path} (~16kHz mono)")
    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)
    audio.export(wav_path, format="wav")
    print("✅ Conversion complete.")
    return wav_path

audio_file = ensure_wav(audio_file)

# -------------------- LOAD MODELS --------------------
print("\n⏳ Loading models...")
whisper_model = whisper.load_model("tiny")
print("✅ Loaded Whisper model")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
wav2vec_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
print("✅ Loaded Wav2Vec2 phoneme model")

# -------------------- TRANSCRIPTION --------------------
def transcribe_audio(file_path):
    print(f"\n🎧 Transcribing: {file_path}")
    result = whisper_model.transcribe(file_path)
    transcribed = result["text"].strip()
    print(f"🗣️ Transcribed Text: {transcribed}")
    return transcribed

# -------------------- SENTENCE MATCH --------------------
def is_sentence_match(expected, actual, threshold=85):
    similarity = fuzz.token_set_ratio(expected.lower(), actual.lower())
    print(f"📊 Sentence similarity: {similarity}%")
    return similarity >= threshold, similarity

# -------------------- EXPECTED PHONEMES --------------------
def get_expected_phonemes(sentence):
    words = sentence.lower().replace(".", "").split()
    word_phonemes = []
    for word in words:
        phones = phonemize(word, language="en-us", backend="espeak", strip=True)
        phones = phones.replace("ː", "").replace(" ", "")
        word_phonemes.append(phones)
    print("\n📘 Expected word-level phonemes:")
    print(word_phonemes)
    return word_phonemes

# -------------------- PHONEME SIMILARITY --------------------
def phoneme_similarity(a, b):
    if not a or not b:
        return 0
    return SequenceMatcher(None, a, b).ratio()

# -------------------- RAW PHONEMES --------------------
def extract_raw_phonemes(audio_path):
    print("\n🔡 Extracting predicted phonemes...")
    speech, sr = torchaudio.load(audio_path)
    if speech.shape[0] > 1:
        speech = torch.mean(speech, dim=0, keepdim=True)
    if sr != 16000:
        speech = torchaudio.functional.resample(speech, sr, 16000)
    speech = speech.squeeze()
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = wav2vec_model(**inputs).logits
    pred_ids = torch.argmax(logits, dim=-1)
    decoded = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
    decoded = decoded.replace("ː","").replace(" ","")
    tokens = list(decoded)
    print("\n📢 Raw decoded phonemes (cleaned):")
    print("".join(tokens))
    return tokens

# -------------------- SMART ALIGNMENT --------------------
def smart_align_demo(expected_phonemes, predicted_stream, threshold=0.6):
    aligned = []
    idx = 0
    pred_str = "".join(predicted_stream)
    
    for target in expected_phonemes:
        best_score = 0
        best_chunk = ""
        best_end = idx
        for end in range(idx+1, len(pred_str)+1):
            chunk = pred_str[idx:end]
            score = phoneme_similarity(chunk, target)
            if score > best_score:
                best_score = score
                best_chunk = chunk
                best_end = end
        if best_score >= threshold:
            aligned.append(best_chunk)
            idx = best_end
        else:
            aligned.append("")  # No match found
    return aligned

# -------------------- PHONEME COMPARISON --------------------
def compare_phonemes(expected, predicted):
    print("\n🧠 Word-level Phoneme Comparison:")
    total_score = 0
    count = len(expected)
    for e, p in zip(expected, predicted):
        score = phoneme_similarity(e, p)*100
        total_score += score
        if p:
            status = "✅" if score > 80 else "❌"
        else:
            status = "❌"
        print(f"{status} Expected: {e} | Predicted: {p} | Similarity: {score:.1f}%")
    overall = total_score / count if count > 0 else 0
    print(f"\n🎯 Overall Phoneme Similarity: {overall:.2f}%")
    return overall

# -------------------- MAIN --------------------
if __name__ == "__main__":
    transcribed_text = transcribe_audio(audio_file)
    is_match, sim_score = is_sentence_match(expected_sentence, transcribed_text)
    if not is_match:
        print(f'\n❌ Your sentence "{transcribed_text}" does not match expected "{expected_sentence}"')
        exit()
    print("\n✅ You passed the pronunciation check.")

    expected_word_phonemes = get_expected_phonemes(expected_sentence)
    predicted_raw_tokens = extract_raw_phonemes(audio_file)

    predicted_word_phonemes = smart_align_demo(expected_word_phonemes, predicted_raw_tokens, threshold=0.5)

    print("\n🎯 Word-level predicted phonemes:")
    print(predicted_word_phonemes)

    compare_phonemes(expected_word_phonemes, predicted_word_phonemes)
