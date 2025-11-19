import whisper
from fuzzywuzzy import fuzz
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from phonemizer import phonemize
import torch
import torchaudio
import os
import warnings
import logging
from difflib import SequenceMatcher
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor

# -------------------- SETUP --------------------
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

expected_sentence = "I was driving my car this evening."
audio_file = "audios/car_wrong.wav"

print(f"Looking for: {audio_file} in {os.getcwd()}")
if not os.path.exists(audio_file):
    print("File not found.")
    exit()
else:
    print("File found.")

# -------------------- LOAD MODELS --------------------
whisper_model = whisper.load_model("tiny")
print("Loaded Whisper model ✅")

feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
tokenizer = Wav2Vec2CTCTokenizer.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
wav2vec_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
print("Loaded Wav2Vec2 phoneme model ✅")


# -------------------- FUNCTIONS --------------------
def transcribe_audio(file_path):
    """Convert speech → text using Whisper"""
    print(f"\n🎧 Transcribing: {file_path}")
    result = whisper_model.transcribe(file_path)
    transcribed = result["text"].strip()
    print(f"🗣️ Transcribed Text: {transcribed}")
    return transcribed


def is_sentence_match(expected, actual, threshold=85):
    """Check sentence similarity using fuzzy matching"""
    similarity = fuzz.token_set_ratio(expected.lower(), actual.lower())
    print(f"📊 Sentence similarity: {similarity}%")
    return similarity >= threshold, similarity


def compare_sentences(expected, actual):
    """Word-level comparison"""
    expected_words = expected.lower().split()
    actual_words = actual.lower().split()
    mismatches = []
    
    for i, expected_word in enumerate(expected_words):
        if i >= len(actual_words):
            mismatches.append((expected_word, "missing"))
            continue
        actual_word = actual_words[i]
        similarity = fuzz.ratio(expected_word, actual_word)
        if similarity < 100:
            mismatches.append((expected_word, actual_word))
    
    return mismatches


def provide_feedback(mismatches):
    """Word-level feedback"""
    if not mismatches:
        print("\n✅ You passed the pronunciation check.")
    else:
        print("\n⚠️ Pronunciation issues found:")
        for idx, (expected, actual) in enumerate(mismatches, start=1):
            print(f'{idx}. You mispronounced "{expected}" as "{actual}"')


# ----------- FIXED + CLEAN extract_phonemes FUNCTION -----------
def extract_phonemes(audio_path):
    """Extract phonemes from speech using Wav2Vec2"""
    print("\n🔡 Extracting phonemes...")

    speech, sr = torchaudio.load(audio_path)

    # Convert stereo → mono
    if speech.shape[0] > 1:
        speech = torch.mean(speech, dim=0, keepdim=True)

    # Resample to 16 kHz
    if sr != 16000:
        speech = torchaudio.functional.resample(speech, sr, 16000)

    speech = speech.squeeze()

    # Process
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)

    with torch.no_grad():
        logits = wav2vec_model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    phonemes = processor.batch_decode(pred_ids)[0]

    # Remove duplicates (CTC cleaning)
    clean = []
    for p in phonemes.split():
        if not clean or p != clean[-1]:
            clean.append(p)

    phoneme_seq = " ".join(clean)
    print(f"🎯 Predicted phonemes: {phoneme_seq}")

    return phoneme_seq


def get_expected_phonemes(sentence):
    """Convert reference text → phoneme sequence"""
    expected_phonemes = phonemize(sentence, language='en-us', backend='espeak', strip=True)
    expected_phonemes = expected_phonemes.replace("ː", "")
    print(f"📖 Expected phonemes: {expected_phonemes}")
    return expected_phonemes


def compare_phonemes(expected, predicted):
    """Detect extra/missing/substituted phonemes"""
    expected_list = expected.split()
    predicted_list = predicted.split()

    matcher = SequenceMatcher(None, expected_list, predicted_list)
    print("\n🧠 Phoneme-level comparison:")

    has_issue = False
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            has_issue = True
            print(f"➡️ {tag.upper()} → Expected: {expected_list[i1:i2]} | Predicted: {predicted_list[j1:j2]}")

    if not has_issue:
        print("✅ Phoneme pronunciation matches well!")


# -------------------- MAIN EXECUTION --------------------
if __name__ == "__main__":
    try:
        transcribed_text = transcribe_audio(audio_file)

        is_match, sim_score = is_sentence_match(expected_sentence, transcribed_text)

        if not is_match:
            print(f'❌ Your sentence "{transcribed_text}" does not match the expected sentence "{expected_sentence}".')
        else:
            mismatches = compare_sentences(expected_sentence, transcribed_text)
            provide_feedback(mismatches)

            # Run phoneme-level MTI detection only if sentence matches
            predicted_phonemes = extract_phonemes(audio_file)
            expected_phonemes = get_expected_phonemes(transcribed_text)
            compare_phonemes(expected_phonemes, predicted_phonemes)

    except Exception as e:
        print(f"🚨 Error: {str(e)}")
