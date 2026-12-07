"""Répliques clonées à partir des voix choisies au casting. Usage : python episode/generer.py <id>"""
import json, os, pathlib, random, sys
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

ICI = pathlib.Path(__file__).resolve().parent
SORTIE = ICI.parent / "sorties" / "episode"
SORTIE.mkdir(parents=True, exist_ok=True)
E = json.loads((ICI / "episode.json").read_text(encoding="utf-8"))
rid = sys.argv[1]
perso, texte = E["repliques"][rid]
v = E["voix"][perso]

torch.set_num_threads(os.cpu_count() or 4)
modele = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu",
                                       dtype=torch.float32, attn_implementation="sdpa")
wav, sr = sf.read(ICI / "refs" / f"{perso}.flac", dtype="float32")
moule = modele.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=v["ref_texte"])
for prise in range(int(os.environ.get("PRISES", "8"))):
    n = v["graine"] + 31 * prise + int(rid[1])
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    temperature = 0.9 if prise % 2 == 0 else 0.65
    wavs, sr = modele.generate_voice_clone(text=texte, language="French", voice_clone_prompt=moule,
                                           max_new_tokens=160, temperature=temperature,
                                           subtalker_temperature=temperature)
    x = np.asarray(wavs[0], dtype=np.float32).squeeze()
    x = x * min(1.0, 0.99 / max(float(np.abs(x).max()), 1e-9))
    sf.write(SORTIE / f"{rid}_{prise}.flac", x, sr, format="FLAC", subtype="PCM_16")
    print(rid, prise, round(len(x) / sr, 2), "s", flush=True)
