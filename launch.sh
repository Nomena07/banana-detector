#!/bin/bash

# Activer l'environnement conda ou virtuel
source ~/miniconda3/etc/profile.d/conda.sh
conda activate banana_detector 2>/dev/null || source banane_env/bin/activate

# Lancer l'interface graphique
python gui.py
