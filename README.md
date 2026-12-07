# Les Braillards

Dessin animé court et braillard : personnages originaux, images dessinées par code, voix de synthèse libres.

## Voix

- `voix/personnages.json` : description de la voix de chaque personnage.
- `voix/repliques.json` : les répliques à dire.
- `voix/generer.py` : génère les prises avec VoxCPM2 ou Qwen3-TTS (licences Apache 2.0), sur processeur.
- Toute modification dans `voix/` relance la génération ; les fichiers arrivent dans `sorties/`.
