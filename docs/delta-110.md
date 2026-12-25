# Better-ARIMA 1.1.0 · Note de méthode

## Portée

La question porte sur la réduction de l'erreur de couverture d'un TXO mensuel acheté, par un TX de même échéance, pendant une séance. La variable d'intérêt est l'écart de valeur en points d'indice. La volatilité implicite est inversée sur le milieu de fourchette du contrat à l'ouverture de la couverture. Les deux observations proviennent des dernières cotations de deux séances régulières successives. On ne dispose pas d'horodatages garantissant la simultanéité des exécutions. Les données sont décrites dans DATA_NOTICE.md.

Les trois évaluations sont séparées. Les hyperparamètres ont été élaborés avec plusieurs essais sur les données modernes, dont les résultats 2024–novembre 2026, et avec les données anciennes jusqu'à fin 2007. Les résultats 1.0.1 de décembre 2026 étaient connus. Une règle et une décision ont été fixées avant calcul des pertes réservées de 2008–2017. Le fichier gel.sha256 permet d'identifier le contenu gelé. Il ne date pas le gel de façon opposable et ne constitue pas un préenregistrement public. Les scripts de rapport, d'interface et les contrôles complémentaires ont été développés autour du noyau fixé.

| Panel | Estimation initiale du filtre | Début des régressions glissantes | Évaluation |
|---|---|---|---|
| historical | 2002–2005 | 2006 | janv. 2008 à déc. 2017 |
| recent | 2018–2021 | 2022 | janv. 2024 à nov. 2026 |
| december | 2018–2021 | 2022 | 1er au 22 déc. 2026 |

Le modèle estime récursivement les variables disponibles à chaque clôture. Son choix par le chercheur utilise une époque ultérieure à 2017. Le résultat principal constitue une réplication historique rétrospective. Le test récent sert au développement. Une généralisation à des dates inédites postérieures aux réglages reste ouverte.

## Données et dates

Entrées OTM ou ATM selon le future, 7 à 90 jours, |log(K/F)| ≤ 0,085, milieu ≥ 5, volume TXO positif et IV entre 2,5 % et 150 %. Les deux fourchettes doivent être positives et non croisées. L'écart coté TXO est plafonné à max(2,5 points, 20 % du milieu), celui du TX à max(9 points, 0,07 % du milieu). Pour la calibration SSVI, 5 à 95 jours et milieu ≥ 2, sur le domaine de l'archive. Si le nombre de points est inférieur à six, l'état précédent est conservé. À la toute première date peu fournie, on part de trois volatilités à 20 %, ρ = −0,45 et η = 0,4.

L'évaluation exclut la dernière séance sans sortie et les intervalles effectifs de plus de cinq jours ou expirés. Le calcul du delta prévoit trois jours le vendredi, deux le samedi et un les autres jours. Aucune sortie observée à t+1 ne sert à calculer ce delta. Les deux références disposent des informations de clôture à t. La qualification des paires liquides dépend des fourchettes et du volume à la sortie. Le panel all_quotes conserve toutes les sorties observées même si elles sont illiquides. Une sortie absente reste absente. Aucune correction de censure non aléatoire n'est supposée.

Les échéances conventionnelles sont les troisièmes mercredis avec les décalages calendaires inscrits dans data.py. Une fermeture exceptionnelle ne réécrit pas le calendrier de décision. Les séances antérieures à 2017 ne portent pas d'indicateur de session dans les archives. Le filtre retient les séances régulières lorsqu'il est présent.

## Règle en points

Soient D le delta Black-76 à l'IV du contrat, v = vega / (F √T) et hq la projection quadratique de la variation d'option financée sur celle du future. La règle figée est

```
h = D + clip( v (0,25 b − 0,10 IV + 0,125 L + M) + 0,125 (hq − D), −0,12, +0,12 )
```

- b mesure la pente historique des résidus de Black par rapport aux variations du future pondérées par v. Les variations et les résidus sont normalisés par F fois la volatilité courte divisée par 16. Les poids journaliers sont divisés par le nombre d'ouvertures. Au-delà de trois unités de mouvement normalisé, un facteur quadratique inverse borne l'influence. La demi-vie est de 252 séances. Le dénominateur est régularisé par 0,004 et b est borné entre −0,35 et 0,18. Le résidu de l'ouverture t entre au plus tôt à la clôture t+1.
- L mesure la réaction de la volatilité courte aux rendements. Sa demi-vie vaut 10 séances. M utilise la moyenne exponentielle de demi-vie 2 du rendement normalisé borné et une composante asymétrique négative. M peut donner une exposition directionnelle. Les détails et les bornes figurent dans hedge_rule.py.
- hq = somme(w ΔF (V′ − V exp(r g/365))) / somme(w ΔF²), avec g prévu et r = 1 %. Les 108 nœuds combinent 12 composantes physiques et neuf points de Gauss–Hermite chacune. Une variation commune agit sur les cinq paramètres de surface à chaque nœud. Le modèle utilise deux vitesses GJR, un état markovien filtré, des innovations en mélange asymétrique, des sauts et des régressions de différences de facteurs ARIMAX glissantes. L'amplitude de la réponse SSVI vaut 0,75. Les conditions de forme concernent la surface statique. Le delta est une couverture empirique, sans revendication de réplication dynamique exacte.
- Le Black-76 de référence vaut exp(−rT) cp Φ(cp d1). La référence Hull–White adaptée au future ajoute v (a + b D + c D²). Les trois coefficients sont estimés par moindres carrés sur le résidu en points multiplié côté explicatif par ΔF, sur 504 séances précédentes, séparément par type, tous les 21 jours de marché. Les options de toutes les méthodes coïncident.
- Pour N options longues identiques, la quantité signée de futures est −N h / 4, d'après les multiplicateurs TXO 50 et TX 200. Les diagnostics avec lots arrondissent cette quantité à l'entier le plus proche, égalités au pair. Les demi-fourchettes modélisent un achat de l'option puis sa revente et un aller-retour du future. Frais, taxes, impact, profondeur, glissement et appels de marge restent hors calcul.

## Tests

Erreur en points à un jour de marché, avec g effectif en jours calendaires et r = 1 % continu.

```
e(h) = V(t+1) − exp(r g/365) V(t) − h(t) [F(t+1) − F(t)]
G = 100 [1 − RMSE(adaptive) / RMSE(référence)]
D(t) = somme des contrats du jour [e(référence)² − e(adaptive)²]
```

L'hypothèse nulle unilatérale est E[D(t)] ≤ 0. Le calcul agrège les pertes par date d'ouverture et garde les dates avec au moins une sortie observable et zéro contrat liquide à zéro. La somme des D(t) est divisée par son écart-type estimé, avec covariances empiriques aux retards 1 à 9 et poids 1 − retard/10. La référence asymptotique est la loi normale sous dépendance suffisamment faible et moments adaptés. L'ajustement de Holm porte exclusivement sur les deux références principales. Le contrôle bilatéral de audit_hedge.py est complémentaire.

Les intervalles percentiles ponctuels de G proviennent de 19 999 tirages de blocs circulaires de dix dates, graine 20261223. Les sorties de tous les modèles sont rééchantillonnées ensemble, sans réestimer les paramètres. Deux critères simultanés sont requis par référence, puis un succès sur les deux références. Voir protocole-avant-test.md. Le test sur les pertes et les intervalles sur le ratio de RMSE utilisent des statistiques et des approximations différentes. Ils peuvent conduire à des verdicts différents. Les valeurs p des sous-groupes, variantes, dates modernes et diagnostics ne sont pas confirmatoires. Décembre ne comprend que quinze dates. Les sorties diffusées se limitent aux estimations ponctuelles de ce panel.

L'ensemble des contrôles par retrait vise l'interprétation de la règle. no_quad retire la quadrature entière, frozen_surface maintient la surface courante dans celle-ci, no_trend retire M. Ces comparaisons ne permettent pas d'attribuer tout le gain à ARIMA. Le script replay_hedge.py transpose l'ancienne procédure de sélection à 2006–2007 pour l'ancienne période. Les paramètres de 2022–2023 servent au panel récent. L'ancienne convention utilise la durée effectivement écoulée pour la projection. Aucune projection quadratique des prix n'est nécessaire à cette seule comparaison des ratios de couverture.

## Fichiers et repères

- summary.json contient les critères, effectifs et réglages. Les empreintes SHA256SUMS excluent l'état de progression, qui est mutable.
- predictions.csv.gz conserve les ouvertures admissibles, même sans sortie. observed, liquid et planned_gap distinguent l'observation, la liquidité finale et la durée prévue. Les champs F1, mid1, cash et gap effectif sont réservés à l'évaluation et aux mises à jour postérieures à la sortie.
- daily_sse.csv contient les sommes d'erreurs au carré, metrics.csv les niveaux de risque, comparisons.csv les gains et intervalles, leave_out.csv les retraits unitaires de dates ou d'années, signals.csv les signaux et availability.csv la couverture de données sur toute l'archive. hedge_state.npz permet de rejouer les ratios.
- [Hull et White, 2017](https://doi.org/10.1016/j.jbankfin.2017.05.006), [Newey et West, 1987](https://www.nber.org/papers/t0055), [Holm, 1979](https://www.jstor.org/stable/4615733), [Gatheral et Jacquier](https://arxiv.org/abs/1204.0646), [TAIFEX TXO](https://www.taifex.com.tw/enl/eng2/tXO) et [TAIFEX TX](https://www.taifex.com.tw/enl/eng2/tX).
