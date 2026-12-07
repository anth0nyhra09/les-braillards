"""Génère les prises de voix sur processeur. Usage : python voix/generer.py voxcpm2|qwen3"""
import gc
import json
import os
import pathlib
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

ICI = pathlib.Path(__file__).resolve().parent
PERSOS = json.loads((ICI / "personnages.json").read_text(encoding="utf-8"))
REPLIQUES = json.loads((ICI / "repliques.json").read_text(encoding="utf-8"))
PRISES = int(os.environ.get("PRISES", "2"))


def graine(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


class Sortie:
    def __init__(self, moteur):
        self.dossier = ICI.parent / "sorties" / moteur
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.infos = []

    def ecrire(self, nom, wav, sr, debut, **plus):
        wav = np.asarray(wav, dtype=np.float32).squeeze()
        crete = float(np.max(np.abs(wav))) if wav.size else 0.0
        if crete > 0.99:
            wav = wav * (0.99 / crete)
        chemin = self.dossier / f"{nom}.flac"
        sf.write(chemin, wav, sr, format="FLAC", subtype="PCM_16")
        self.infos.append({"fichier": chemin.name, "duree": round(len(wav) / sr, 2),
                           "calcul_s": round(time.time() - debut, 1), **plus})
        (self.dossier / "infos.json").write_text(
            json.dumps(self.infos, ensure_ascii=False, indent=1), encoding="utf-8")
        print(self.infos[-1], flush=True)
        return chemin


def voxcpm2():
    from voxcpm import VoxCPM

    modele = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False,
                                    optimize=False, device="cpu")
    sr = modele.tts_model.sample_rate
    sortie = Sortie("voxcpm2")
    refs = {}
    for nom, p in PERSOS.items():
        t = time.time()
        graine(p["graine"])
        wav = modele.generate(text=f"({p['voix']}){p['reference']}",
                              cfg_value=2.0, inference_timesteps=10)
        refs[nom] = sortie.ecrire(f"ref_{nom}", wav, sr, t, texte=p["reference"])
    for r in REPLIQUES:
        p = PERSOS[r["perso"]]
        for prise in range(PRISES):
            t = time.time()
            graine(p["graine"] + 100 * (prise + 1))
            wav = modele.generate(text=f"({p['jeu']}){r['texte']}",
                                  reference_wav_path=str(refs[r["perso"]]),
                                  cfg_value=2.0, inference_timesteps=10)
            sortie.ecrire(f"{r['id']}_{prise}", wav, sr, t, texte=r["texte"], perso=r["perso"])


def qwen3():
    from qwen_tts import Qwen3TTSModel

    def charger(nom):
        return Qwen3TTSModel.from_pretrained(
            f"Qwen/Qwen3-TTS-12Hz-1.7B-{nom}", device_map="cpu",
            dtype=torch.float32, attn_implementation="sdpa")

    sortie = Sortie("qwen3")
    createur = charger("VoiceDesign")
    refs = {}
    for nom, p in PERSOS.items():
        t = time.time()
        graine(p["graine"])
        wavs, sr = createur.generate_voice_design(
            text=p["reference"], language="French", instruct=p["voix"], max_new_tokens=360)
        refs[nom] = (np.asarray(wavs[0], dtype=np.float32), sr)
        sortie.ecrire(f"ref_{nom}", wavs[0], sr, t, texte=p["reference"])
    del createur
    gc.collect()

    cloneur = charger("Base")
    moules = {nom: cloneur.create_voice_clone_prompt(ref_audio=ref, ref_text=PERSOS[nom]["reference"])
              for nom, ref in refs.items()}
    for r in REPLIQUES:
        p = PERSOS[r["perso"]]
        for prise in range(PRISES):
            t = time.time()
            graine(p["graine"] + 100 * (prise + 1))
            wavs, sr = cloneur.generate_voice_clone(
                text=r["texte"], language="French",
                voice_clone_prompt=moules[r["perso"]], max_new_tokens=240)
            sortie.ecrire(f"{r['id']}_{prise}", wavs[0], sr, t, texte=r["texte"], perso=r["perso"])


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    {"voxcpm2": voxcpm2, "qwen3": qwen3}[sys.argv[1]]()
