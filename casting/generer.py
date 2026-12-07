"""Casting : une voix par personnalité (Qwen3 VoiceDesign), puis répliques clonées avec Base."""
import gc, json, os, pathlib, random, time
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

ICI = pathlib.Path(__file__).resolve().parent
SORTIE = ICI.parent / "sorties" / "casting"
SORTIE.mkdir(parents=True, exist_ok=True)
CASTING = json.loads((ICI / "casting.json").read_text(encoding="utf-8"))
PRISES = int(os.environ.get("PRISES", "2"))


def graine(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)


def charger(nom):
    return Qwen3TTSModel.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-1.7B-{nom}", device_map="cpu",
                                         dtype=torch.float32, attn_implementation="sdpa")


def ecrire(nom, wav, sr, debut):
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    wav = wav * min(1.0, 0.99 / max(float(np.abs(wav).max()), 1e-9))
    sf.write(SORTIE / f"{nom}.flac", wav, sr, format="FLAC", subtype="PCM_16")
    print(nom, round(len(wav) / sr, 2), "s, calcul", round(time.time() - debut), "s", flush=True)


torch.set_num_threads(os.cpu_count() or 4)
voix = {k: v for groupe in CASTING.values() for k, v in groupe.items()}
createur = charger("VoiceDesign")
refs = {}
for k, p in voix.items():
    t = time.time(); graine(p["graine"])
    wavs, sr = createur.generate_voice_design(text=p["reference"], language="French",
                                              instruct=p["voix"], max_new_tokens=360)
    refs[k] = (np.asarray(wavs[0], dtype=np.float32), sr)
    ecrire(f"{k}_ref", wavs[0], sr, t)
del createur; gc.collect()
cloneur = charger("Base")
for k, p in voix.items():
    moule = cloneur.create_voice_clone_prompt(ref_audio=refs[k], ref_text=p["reference"])
    for i, texte in enumerate(p["repliques"]):
        for prise in range(PRISES):
            t = time.time(); graine(p["graine"] + 100 * (prise + 1) + i)
            wavs, sr = cloneur.generate_voice_clone(text=texte, language="French",
                                                    voice_clone_prompt=moule, max_new_tokens=200)
            ecrire(f"{k}_{i}_{prise}", wavs[0], sr, t)
