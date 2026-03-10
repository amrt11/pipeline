import sys
import os
import json
import torch
import numpy as np
from scipy.io.wavfile import write

# --------- PATHS ----------
sys.path.append("tacotron2/")
sys.path.append("tacotron2/hifi-gan/")

from hparams import HParams
from tacotron2.model import Tacotron2
from tacotron2.text import text_to_sequence
from tacotron2.hifi_gan.env import AttrDict
from tacotron2.hifi_gan.meldataset import MAX_WAV_VALUE
from tacotron2.hifi_gan.models import Generator


# --------- LOAD MODELS ----------
def load_models():
    print("Loading Tacotron2...")

    hparams = HParams()
    hparams.sampling_rate = 22050
    hparams.max_decoder_steps = 4000  # If it doesn't stop by 5000, it's hallucinating
    hparams.gate_threshold = 0.05  # More aggressive stopping

    tacotron = Tacotron2(hparams)

    tacotron_ckpt = "/Users/sufalpaudel/Desktop/pipeline/Shruti_finetuned"
    if not os.path.exists(tacotron_ckpt):
        raise FileNotFoundError(f"Tacotron2 checkpoint not found: {tacotron_ckpt}")

    tacotron.load_state_dict(
        torch.load(tacotron_ckpt, map_location="cpu")["state_dict"]
    )
    tacotron.eval()

    print("Loading HiFi-GAN...")

    hifigan_ckpt = "hifimodel"
    if not os.path.exists(hifigan_ckpt):
        raise FileNotFoundError(f"HiFi-GAN checkpoint not found: {hifigan_ckpt}")

    with open("/Users/sufalpaudel/Desktop/pipeline/tacotron2/hifi_gan/config_v1.json") as f:
        h = AttrDict(json.load(f))

    hifigan = Generator(h)
    hifigan.load_state_dict(
        torch.load(hifigan_ckpt, map_location="cpu")["generator"]
    )
    hifigan.eval()
    hifigan.remove_weight_norm()

    return tacotron, hifigan, hparams


# --------- READ TEXT (NO EXTRA PREPROCESSING) ----------
def read_text_lines(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


# --------- SPLIT LONG SENTENCES INTO SAFE CHUNKS ----------
def split_long_line(text, max_chars=80):
    """
    Split text into smaller parts for Tacotron2.
    Word-aware splitting on punctuation, commas, or spaces.
    """
    if len(text) <= max_chars:
        return [text]

    # Split by common Nepali sentence endings first
    raw_parts = []
    current = ""
    for char in text:
        current += char
        if char in "।?!":
            raw_parts.append(current.strip())
            current = ""
    if current.strip():
        raw_parts.append(current.strip())

    parts = []
    for p in raw_parts:
        if len(p) <= max_chars:
            parts.append(p)
        else:
            # Word-aware split by comma or space
            words = p.replace(",", ", ").split(" ")
            temp = ""
            for w in words:
                if not w: continue
                # check if adding this word exceeds limit
                if len(temp) + len(w) + 1 < max_chars:
                    temp += (" " if temp else "") + w
                else:
                    if temp: parts.append(temp.strip())
                    temp = w
            if temp: parts.append(temp.strip())
            
    return [p for p in parts if len(p) > 2] # ignore very tiny fragments


# --------- SYNTHESIS FUNCTION ----------
def synthesize(text, tacotron, hifigan):
    # CRITICAL: Append EOS token if missing
    if not text.endswith(";"):
        text = text + ";"
        
    seq = text_to_sequence(text, ["transliteration_cleaners"])

    # Skip extremely short sequences
    if len(seq) < 5:
        print("Skipping very short line:", repr(text))
        return None

    sequence = torch.LongTensor(seq)[None, :]

    with torch.no_grad():
        _, mel_postnet, _, _ = tacotron.inference(sequence)
        audio = hifigan(mel_postnet.float())
        audio = audio * MAX_WAV_VALUE

    return audio.squeeze().cpu().numpy()


# --------- MAIN SCRIPT ----------
if __name__ == "__main__":

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_TEXT_FILE = "/Users/sufalpaudel/Desktop/pipeline/input.txt"
    OUTPUT_WAV_FILE = os.path.join(SCRIPT_DIR, "output.wav")

    tacotron, hifigan, hparams = load_models()

    lines = read_text_lines(INPUT_TEXT_FILE)
    print(f"Loaded {len(lines)} lines from input.txt")

    audio_segments = []

    for idx, line in enumerate(lines, 1):
        parts = split_long_line(line)  # split long sentences 

        for part in parts:
            print(f"Synthesizing line {idx}: {part[:40]}...")
            audio = synthesize(part, tacotron, hifigan)
            if audio is not None:
                audio_segments.append(audio)

    if not audio_segments:
        raise RuntimeError("No audio generated.")

    # Concatenate all audio
    final_audio = np.concatenate(audio_segments)

    # Normalize audio
    final_audio = final_audio / (np.max(np.abs(final_audio)) + 1e-7)
    final_audio = np.int16(final_audio * 32767)

    write(OUTPUT_WAV_FILE, hparams.sampling_rate, final_audio)
    print(f"Audio saved as: {OUTPUT_WAV_FILE}")