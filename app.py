import os
import uuid
import warnings
import logging
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from difflib import SequenceMatcher
from fuzzywuzzy import fuzz
from pydub import AudioSegment
import whisper
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from phonemizer import phonemize

# Suppress warnings/logging
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import transformers
transformers.logging.set_verbosity_error()
torch._C._log_api_usage_once = lambda *args, **kwargs: None

app = Flask(__name__)
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ----- Sentence array (expected sentences) -----
SENTENCES = [
    "I was driving my car this evening.",
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore.",
    "I went to school this morning."
]

# -------------------- Load models once --------------------
print("Loading Whisper model (tiny)...")
whisper_model = whisper.load_model("tiny")
print("Loaded Whisper.")

print("Loading Wav2Vec2 processor & model...")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
wav2vec_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
print("Loaded Wav2Vec2 phoneme model.")

# -------------------- Helpers --------------------
def ensure_wav(path_in):
    """
    Convert any input audio (mp3/webm/ogg/...) to 16kHz mono WAV using pydub.
    Returns the wav filepath.
    """
    base, ext = os.path.splitext(path_in)
    wav_path = base + ".wav"
    # If already wav at 16k and mono, skip conversion (pydub doesn't easily expose sample rate check)
    print(f"Converting {path_in} -> {wav_path} (16k mono)")
    audio = AudioSegment.from_file(path_in)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)
    audio.export(wav_path, format="wav")
    return wav_path

def transcribe_audio_whisper(wav_path):
    print("Transcribing with Whisper:", wav_path)
    res = whisper_model.transcribe(wav_path)
    text = res.get("text","").strip()
    return text

def is_sentence_match(expected, actual, threshold=85):
    similarity = fuzz.token_set_ratio(expected.lower(), actual.lower())
    return (similarity >= threshold, similarity)

def get_expected_phonemes(sentence):
    """
    Returns list of phoneme strings for each word using phonemizer (espeak backend).
    e.g. ['aɪ','wʌz', ...]
    """
    words = sentence.lower().replace(".", "").split()
    word_phonemes = []
    for w in words:
        phones = phonemize(w, language="en-us", backend="espeak", strip=True)
        phones = phones.replace("ː","").replace(" ","")
        word_phonemes.append(phones)
    return word_phonemes

def phoneme_similarity(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def extract_raw_phonemes(wav_path):
    """
    Use wav2vec processor+model to get a decoded string of phoneme-like tokens,
    then return list(tokens)
    """
    speech, sr = torchaudio.load(wav_path)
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
    return tokens

def smart_align_demo(expected_phonemes, predicted_stream, threshold=0.6):
    aligned = []
    idx = 0
    pred_str = "".join(predicted_stream)
    for target in expected_phonemes:
        best_score, best_chunk, best_end = 0, "", idx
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
            aligned.append("")  # no match
    return aligned

def compare_phonemes(expected, predicted):
    results = []
    total = 0.0
    for e, p in zip(expected, predicted):
        score = phoneme_similarity(e, p) * 100
        total += score
        match = (score > 80)
        results.append({
            "expected": e,
            "predicted": p,
            "score": round(score, 2),
            "match": match
        })
    overall = round((total / len(expected)) if len(expected) else 0.0, 2)
    return results, overall

# -------------------- Routes --------------------
@app.route("/")
def index():
    # pass sentences to template for frontend selection/flow
    return render_template("index.html", sentences=SENTENCES)

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Expects multipart/form-data:
    - audio: File (webm/ogg/mp3/wav)
    - expected_idx OR expected_sentence: index into sentences or sentence text
    """
    if "audio" not in request.files:
        return jsonify({"error":"no audio file"}), 400

    f = request.files["audio"]
    filename = secure_filename(f.filename)
    uid = str(uuid.uuid4())[:8]
    save_path = os.path.join(UPLOAD_DIR, f"{uid}_{filename}")
    f.save(save_path)

    # Determine expected sentence
    expected_sentence = None
    if request.form.get("expected_idx") is not None:
        try:
            idx = int(request.form.get("expected_idx"))
            expected_sentence = SENTENCES[idx]
        except:
            expected_sentence = SENTENCES[0]
    elif request.form.get("expected_sentence"):
        expected_sentence = request.form.get("expected_sentence")
    else:
        expected_sentence = SENTENCES[0]

    # Convert to WAV (16k mono)
    try:
        wav_path = ensure_wav(save_path)
    except Exception as e:
        return jsonify({"error":"audio conversion failed", "detail": str(e)}), 500

    # Transcribe with Whisper
    try:
        transcribed = transcribe_audio_whisper(wav_path)
    except Exception as e:
        transcribed = ""
        print("Whisper transcription error:", e)

    # Sentence match
    match_bool, sentence_similarity = is_sentence_match(expected_sentence, transcribed, threshold=0)
    # NOTE: we don't enforce a threshold here; we still return similarity value.

    # Expected phonemes
    expected_word_phonemes = get_expected_phonemes(expected_sentence)

    # Predicted raw tokens (via wav2vec)
    try:
        predicted_raw_tokens = extract_raw_phonemes(wav_path)
    except Exception as e:
        predicted_raw_tokens = []
        print("Wav2vec extraction error:", e)

    # Align predicted tokens to expected words
    predicted_word_phonemes = smart_align_demo(expected_word_phonemes, predicted_raw_tokens, threshold=0.5)

    # Compare
    comparison, overall_phoneme_similarity = compare_phonemes(expected_word_phonemes, predicted_word_phonemes)

    # Build JSON
    response = {
        "transcribed_text": transcribed,
        "sentence_similarity": sentence_similarity,
        "expected_word_phonemes": expected_word_phonemes,
        "predicted_word_phonemes": predicted_word_phonemes,
        "comparison": comparison,
        "overall_phoneme_similarity": overall_phoneme_similarity
    }

    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
