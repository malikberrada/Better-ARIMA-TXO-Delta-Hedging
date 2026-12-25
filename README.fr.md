# Better-ARIMA · Valorisation et couverture delta des options TXO

[English](README.md) · [Pricing](reference/pricing/README.md) · [Méthode de couverture](docs/delta-110.md) · [Protocole historique](docs/protocole-avant-test.md) · [Résultats de référence](reference/README.md)

Le modèle prévoit l’évolution d’une surface de volatilité implicite SSVI sous contraintes de non-arbitrage statique. Il combine cette prévision avec un filtre de volatilité à deux vitesses, des régimes de marché, des sauts et des corrections estimées sur les erreurs de couverture passées. L’expérience compare le delta adaptatif à Black-76 et à une adaptation de Hull–White sur les mêmes contrats TXO, couverts par des futures TX de même échéance.

## Reproduction complète sous Windows

Ouvrir PowerShell dans le dossier du dépôt. Prévoir **CPython 3.12 x64** et une connexion à PyPI pour les dépendances. Les 904 284 cotations filtrées sont incluses. Pour le GPU, utiliser un pilote NVIDIA compatible avec NVRTC 12.9. La compilation Windows passe par Zig installé avec pip. Elle se fait sans CMake, Visual Studio ni nvcc.

```powershell
py -3.12 -c "import sys, struct; print(sys.executable, sys.version, 8 * struct.calcsize('P'))"
py -3.12 .\reproduce.py --device cuda --workers 12 --out runs\replica --replay
```

La première ligne doit indiquer Python 3.12 et 64 bits. Si le lanceur ne trouve pas cette version, vérifier les interpréteurs avec `py -0p`. Si un ancien environnement utilise une autre version, repartir d’une copie vierge du dépôt. Le script installe les versions de référence dans la `.venv` du projet. L’activation manuelle est facultative. Pour le CPU, remplacer `cuda` par `cpu`.

Le script vérifie les empreintes, construit et installe la wheel, teste le moteur, calcule les trois périodes, refait les statistiques avec un script indépendant, compare les fichiers aux résultats corrigés, vérifie la valorisation sur les deux périodes et lance les tests. L’option `--replay` ajoute six vérifications avec des historiques tronqués et une comparaison à l’ancienne couverture. Sans `--out`, le script crée un répertoire horodaté à chaque exécution. Il refuse d’écraser un dossier existant.

**Suivi depuis un second terminal** pendant l’étude de couverture

```powershell
.\.venv\Scripts\better-arima.exe status runs\replica\study --watch
```

La commande de suivi se termine à la fin de l’étude. Pour connaître l’étape de la procédure complète, consulter le fichier de validation.

```powershell
Get-Content .\runs\replica\validation.json -Raw
```

Le message **REPRODUCTION PASS** confirme la concordance numérique et la réussite des tests. La décision statistique se lit séparément dans `study\summary.json`, champ `joint_criteria`.

## Valorisation des options TXO

Le tableau distingue deux questions. Avant le mouvement du future, quelle prime prévoir pour la prochaine clôture ? Une fois ce mouvement observé, quel prix donner à l’option sans utiliser sa cotation finale ? La référence conserve la volatilité implicite du contrat.

| Période et information disponible | RMSE de référence | RMSE du modèle | Gain de RMSE | IC à 95 % |
|---|---:|---:|---:|---:|
| 2024–nov. 2026 · prévision | 183,002 | 181,839 | +0,636 % | [−0,075 %, +1,299 %] |
| 2024–nov. 2026 · revalorisation conditionnelle | 40,328 | 35,710 | **+11,452 %** | [+4,349 %, +18,229 %] |
| Déc. 2026 · prévision | 413,769 | 408,844 | +1,190 % | [−0,372 %, +4,175 %] |
| Déc. 2026 · revalorisation conditionnelle | 50,887 | 36,206 | +28,851 % | [−3,279 %, +43,159 %] |

Sur les 17 821 paires liquides de la période principale, l’avantage apparaît surtout en revalorisation conditionnelle. En prévision, reprendre la dernière prime donne une RMSE de 181,809 points, très proche des 181,839 du modèle. En décembre, les deux intervalles couvrent zéro sur seulement 15 séances. Les intervalles du pricing utilisent 3 000 tirages par blocs de dix dates, ou trois dates en décembre.

![Écarts de RMSE selon le régime et l’information disponible](docs/pricing-gains.svg)

### Reproduire uniquement le pricing

```powershell
py -3.12 .\reproduce.py --pricing-only --device cuda --workers 12 --out runs\prices
```

Les deux expériences se trouvent dans `runs\prices\pricing` et `runs\prices\pricing_december`. L’[audit indépendant](audit_pricing.py) recalcule les deux références à IV constante, les erreurs et les intervalles. Les [330 lignes de mesures et 364 comparaisons](reference/pricing/README.md) sont conservées avec les diagnostics. Dans un second terminal, la commande de suivi affiche l’étape et son temps restant estimé.

```powershell
.\.venv\Scripts\better-arima.exe status runs\prices\pricing --watch
```

### Calculer le prix d’un contrat et simuler la séance suivante

```powershell
.\.venv\Scripts\better-arima.exe price --run runs\prices\pricing --date 20261130 --forward 41284 --strike 41100 --days 16 --type put --device cuda
.\.venv\Scripts\better-arima.exe forecast --run runs\prices\pricing --date 20261130 --gap 1 --shock=-0.01 --device cuda --out runs\prices\scenario.csv
```

Le 30 novembre 2026, ce put vaut **1 449,203 points** sur la surface SSVI du jour. Le milieu de fourchette observé est de 1 430 points. Le delta de surface vaut −0,40667 et la volatilité implicite ajustée 44,778 %. Cette valorisation utilise le carnet du jour. Elle se distingue du test sur la prochaine clôture.

Le second calcul traite 56 contrats. Pour ce même put, `pre_opt` donne une prévision de 1 428,669 points. Avec un rendement logarithmique hypothétique de −0,01 sur le future, `cond_opt` atteint 1 607,766 points. Changer le scénario modifie la revalorisation conditionnelle et conserve la prévision initiale.

Après installation, `better-arima pricing` utilise la grille commune par défaut. La commande historique `run` garde sa grille locale par défaut. Pour reproduire directement les deux calculs avec des barres de progression, utiliser des répertoires neufs.

```powershell
.\.venv\Scripts\better-arima.exe pricing --device cuda --workers 12 --bootstrap 3000 --out runs\pricing_recent
.\.venv\Scripts\better-arima.exe pricing --device cuda --workers 12 --bootstrap 3000 --december --out runs\pricing_decembre
```

## Résultats corrigés de couverture delta

| Période | Paires liquides | Gain de RMSE contre Black-76 | Gain contre Hull–White adapté | Interprétation |
|---|---:|---:|---:|---|
| 2008–2017 | 58 869 | 8,255 % | 5,506 % | Les deux critères sont satisfaits pour chaque référence |
| Janv. 2024–nov. 2026 | 17 821 | 6,792 % | 5,888 % | Résultat exploratoire. La valeur p ajustée contre Black-76 atteint 0,0553 |
| 1ᵉʳ–22 déc. 2026 | 624 | 14,481 % | 13,754 % | Résultat descriptif sur 15 séances |

Les gains portent sur la racine de l’erreur quadratique moyenne, en points d’indice, avec une couverture fractionnaire d’une séance avant coûts. Sur 2008–2017, cette erreur passe de 9,848 pour Black-76 et 9,562 pour Hull–White à 9,035 pour la règle complète. Les deux valeurs p unilatérales corrigées par Holm sont 0,008402 et 0,003958. Les intervalles à 95 % reposent sur 19 999 tirages par blocs circulaires de dix dates.

La règle utilise les informations disponibles à la clôture pour calculer le delta. Son élaboration a bénéficié de données ultérieures à 2017. La comparaison historique reste donc rétrospective. Le filtre de liquidité dépend aussi de la sortie observée. L’étude ne démontre ni un avantage prospectif ni un gain attribuable au seul ARIMA. En décembre, retirer toute l’année viderait l’échantillon. Le rapport corrigé garde uniquement 30 retraits journaliers, soit 15 dates pour deux références.

Le sous-dossier `pricing` conserve le [protocole de valorisation 1.0.1](docs/methodes.md). Son gain de couverture de 1,124 % correspond à l’ancienne règle.

## Compilation seule et commandes séparées

Pour générer et installer `dist\better_arima-1.1.0-py3-none-win_amd64.whl` à partir du code source, puis vérifier le GPU, exécuter la première ligne. Les suivantes permettent de choisir les étapes manuellement.

```powershell
py -3.12 .\build_install.py --locked --verify-gpu
.\.venv\Scripts\better-arima.exe --version
.\.venv\Scripts\better-arima.exe hedge-study --device cuda --workers 12 --bootstrap 19999 --out runs\delta
.\.venv\Scripts\python.exe -I .\audit_hedge.py --run runs\delta --out runs\audit.json
.\.venv\Scripts\python.exe -I .\replay_hedge.py --run runs\delta --out runs\controles --device cpu --workers 12
```

Pour une compilation CPU, omettre `--verify-gpu`. L’option `--cuda` de compilation teste seulement la génération du PTX sm_86, en plus des tests CPU. Le mode explicite `--device cuda` échoue si le GPU est indisponible. Les versions sont fixées dans [requirements](requirements). Conserver ce dossier avec les sources. L’installation libre via `pip install .` utilise les plages de versions de `pyproject.toml`.

Pour recalculer la valorisation et tester également l’API de prévision, utiliser un nouveau dossier.

```powershell
.\.venv\Scripts\better-arima.exe run --device cuda --grid shared --workers 12 --bootstrap 3000 --out runs\legacy
$env:BA_TEST_RUN = (Resolve-Path .\runs\legacy).Path
.\.venv\Scripts\python.exe -I -m unittest discover -s tests -v
```

Pour obtenir les ratios de couverture du 30 novembre 2026 après la reproduction complète, exécuter la commande suivante.

```powershell
.\.venv\Scripts\better-arima.exe hedge-book --run runs\replica\study\recent --date 20261130 --device cuda --out runs\deltas.csv
```

La colonne `hedge_adaptive` contient le ratio en points. La colonne `n_TX_long_option` donne la quantité théorique signée de futures TX par option TXO achetée. Avec `--book carnet.csv`, fournir les champs `F,K,days,cp,mid`, une seule valeur de F par échéance, une maturité de 7 à 90 jours et un signe de +1 pour un call ou −1 pour un put.

## Linux et données

Sous Linux x86-64, prévoir Python 3.12 avec venv et un compilateur C++17.

```bash
python3.12 reproduce.py --device cpu --workers 4 --replay
```

Les [données TAIFEX](DATA_NOTICE.md) sont fournies sous leur licence d’origine avec les transformations et les empreintes des 72 réponses sources. Après installation, le moteur peut fonctionner hors ligne. Les commandes facultatives `download` et `download-history` permettent de reconstruire les extraits dans un autre dossier. Les archives en ligne peuvent évoluer. Conserver les données livrées pour reproduire les chiffres de référence.
