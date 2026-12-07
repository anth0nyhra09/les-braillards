"""Mesure la ressemblance de chaque prise avec la voix choisie (empreinte vocale)."""
import json, pathlib, sys
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

ICI = pathlib.Path(__file__).resolve().parent
SORTIE = ICI.parent / "sorties" / "episode"
E = json.loads((ICI / "episode.json").read_text(encoding="utf-8"))
rid = sys.argv[1]
enc = VoiceEncoder("cpu")
ref = enc.embed_utterance(preprocess_wav(ICI / "refs" / f"{E['repliques'][rid][0]}.flac"))
notes = {f.name: round(float(np.dot(ref, enc.embed_utterance(preprocess_wav(f)))), 3)
         for f in sorted(SORTIE.glob(f"{rid}_*.flac"))}
(SORTIE / f"{rid}_notes.json").write_text(json.dumps(notes, indent=1))
print(notes)
