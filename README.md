Projet 4 · Sous-échantillonnage adaptatif dans les CNN
ENS de Fès · Master IADAIG · VOTS · 2026–2027
Encadrement du Pr Youssef Ouakrim

Comment réduire la taille des cartes de caractéristiques tout en préservant la précision et la stabilité des prédictions quand une image se décale de quelques pixels ?

Nous comparons plusieurs méthodes de pooling sur CIFAR-10. Pour le module AASP (Adaptive Anti-Aliasing Statistical Pooling), nous proposons de combiner cinq statistiques locales, puis de filtrer le résultat avant le sous-échantillonnage. Un coefficient appris par canal réglera la force du filtrage. Nous évaluerons aussi cette approche en débruitage avec un U-Net.

Avancement — Les essais pilotes de classification sont terminés pour six méthodes. Les résultats AASP, les tests de translation et les expériences de débruitage restent à venir.
Démarrage rapide
Google Colab
1. Ouvrir Google Colab et importer [Hamza_CNN.ipynb](notebooks/Hamza_CNN.ipynb) dans une session neuve. Exécuter les cellules dans l’ordre pour vérifier le pooling et effectuer un premier pas d’apprentissage.
2. Pour les essais comparatifs, ouvrir [Hamza_Pilotes.ipynb](notebooks/Hamza_Pilotes.ipynb) dans une nouvelle session avec GPU. Les deux historiques MaxPool sont intégrés. Le notebook entraîne les cinq autres méthodes aux deux taux choisis.
3. Télécharger les résultats avant la fermeture de la session. Conserver les poids et les données hors du dépôt.
Les notebooks contiennent leurs propres définitions. Le premier écrit deux fichiers Python dans le dossier de travail. Pour tester les modifications apportées à models/, utiliser le contrôle local ci-dessous.
Contrôle local des modules
Dans un environnement Python 3.11, depuis la racine du dépôt, lancer dans le terminal
python -m pip install -r requirements.txt
Puis exécuter ce code en Python depuis le même dossier. Il ne nécessite ni GPU ni téléchargement de CIFAR-10.
import torch
from models.cnn import CNN
from models.pooling import BlurPool

x = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    assert BlurPool(stride=1)(x).shape == x.shape
    assert BlurPool(stride=2)(x).shape == (2, 3, 16, 16)
    for method in ("max", "blur", "ll", "full", "grouped", "max_blur", "half"):
        scores = CNN(method).eval()(x)
        assert scores.shape == (2, 10)
        print(method, "OK")
Résultats pilotes sur CIFAR-10
Trois blocs de deux convolutions 3 × 3 avec ReLU utilisent successivement 32, 64 et 128 canaux. Chaque bloc réduit la résolution de moitié. Une moyenne spatiale globale puis une couche linéaire produisent dix scores.

Pour chaque taux, nous avons retenu la meilleure précision de validation sur cinq époques avec Adam, des lots de 64 et la graine 42. Sur 60 000 images, 45 000 servent à l’entraînement, 5 000 à la validation et 10 000 sont réservées au test final.
Méthode	Clé Python	LR 0,001	LR 0,0003
MaxPool	max	68,00 %	55,72 %
Haar LL	ll	67,44 %	60,18 %
Maximum dense puis BlurPool	max_blur	65,96 %	58,02 %
Haar avec projection complète	full	63,22 %	56,26 %
BlurPool	blur	62,30 %	51,36 %
Haar avec projection groupée	grouped	58,68 %	50,48 %
Le taux 0,001 est retenu pour ces six méthodes. MaxPool et Haar LL sont séparés de 0,56 point. Une seule graine ne permet pas de conclure que cet écart est reproductible. La variante half (LL/2) sert à étudier les amplitudes séparément.

[Journal par époque](results/journal.csv) · [Comparaison](results/comparaison.csv) · [Taux retenus](results/taux_retenus.csv) · [Courbes](results/courbes.png)
Travail en équipe
Membre	Responsabilités	Branche proposée
Hamza Ikhibi	BlurPool, Haar, CNN et classification	hamza
Ahmed Bahij	Pooling statistique, AASP et ablations	ahmed
Mohamed Sahil	U-Net, débruitage, mesures de coût et journal	mohamed
Pour des dimensions paires, chaque couche de pooling transforme un tenseur (B, C, H, W) en (B, C, H/2, W/2). Utiliser BlurPool(stride=1) pour filtrer sans changer la résolution dans AASP.

Créer chaque branche depuis la même version de main. Proposer les modifications par pull request et vérifier les dimensions avant de fusionner. Les expériences finales de classification sont prévues sur 30 époques avec les graines 42, 123 et 2026.
