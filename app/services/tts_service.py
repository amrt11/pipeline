import os
import sys
import uuid
import json
import torch
import numpy as np
import tempfile
from scipy.io.wavfile import write
from pathlib import Path

BASE_DIR = "/Users/sufalpaudel/Desktop/pipeline"
sys.path.append(os.path.join(BASE_DIR, "tacotron2"))
sys.path.append(os.path.join(BASE_DIR, "tacotron2/hifi-gan"))

from hparams import HParams
from tacotron2.model import Tacotron2
from tacotron2.text import text_to_sequence
from tacotron2.hifi_gan.env import AttrDict
from tacotron2.hifi_gan.meldataset import MAX_WAV_VALUE
from tacotron2.hifi_gan.models import Generator

_TACOTRON = None
_HIFIGAN = None
_HPARAMS = None

def load_models():
    global _TACOTRON, _HIFIGAN, _HPARAMS
    if _TACOTRON is not None and _HIFIGAN is not None:
        return

    print("Loading Tacotron2...")
    hparams = HParams()
    hparams.sampling_rate = 22050
    hparams.max_decoder_steps = 4000
    hparams.gate_threshold = 0.05

    tacotron = Tacotron2(hparams)
    tacotron_ckpt = os.path.join(BASE_DIR, "Shruti_finetuned")
    tacotron.load_state_dict(torch.load(tacotron_ckpt, map_location="cpu")["state_dict"])
    tacotron.eval()

    print("Loading HiFi-GAN...")
    hifigan_ckpt = os.path.join(BASE_DIR, "hifimodel")
    with open(os.path.join(BASE_DIR, "tacotron2", "hifi_gan", "config_v1.json")) as f:
        h = AttrDict(json.load(f))
    hifigan = Generator(h)
    hifigan.load_state_dict(torch.load(hifigan_ckpt, map_location="cpu")["generator"])
    hifigan.eval()
    hifigan.remove_weight_norm()

    _TACOTRON = tacotron
    _HIFIGAN = hifigan
    _HPARAMS = hparams

def split_long_line(text, max_chars=80):
    if len(text) <= max_chars:
        return [text]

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
            words = p.replace(",", ", ").split(" ")
            temp = ""
            for w in words:
                if not w: continue
                if len(temp) + len(w) + 1 < max_chars:
                    temp += (" " if temp else "") + w
                else:
                    if temp: parts.append(temp.strip())
                    temp = w
            if temp: parts.append(temp.strip())
            
    return [p for p in parts if len(p) > 2]

def synthesize_text(text, tacotron, hifigan):
    if not text.endswith(";"):
        text = text + ";"
        
    seq = text_to_sequence(text, ["transliteration_cleaners"])

    if len(seq) < 5:
        return None

    sequence = torch.LongTensor(seq)[None, :]

    with torch.no_grad():
        _, mel_postnet, _, _ = tacotron.inference(sequence)
        audio = hifigan(mel_postnet.float())
        audio = audio * MAX_WAV_VALUE

    return audio.squeeze().cpu().numpy()

def generate_speech(text: str) -> bytes:
    """
    Generate speech using Tacotron2 and HiFi-GAN models and return WAV bytes.
    """
    import io
    load_models()

    parts = split_long_line(text)
    audio_segments = []

    for part in parts:
        audio = synthesize_text(part, _TACOTRON, _HIFIGAN)
        if audio is not None:
            audio_segments.append(audio)

    if not audio_segments:
        raise ValueError("No valid audio could be generated for the given text.")

    final_audio = np.concatenate(audio_segments)
    final_audio = final_audio / (np.max(np.abs(final_audio)) + 1e-7)
    final_audio = np.int16(final_audio * 32767)

    # Write audio to an in-memory buffer
    audio_buffer = io.BytesIO()
    write(audio_buffer, _HPARAMS.sampling_rate, final_audio)
    
    return audio_buffer.getvalue()
