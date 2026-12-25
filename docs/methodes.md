# Étude de valorisation et couverture de la version 1.0.1

Ce document concerne uniquement la commande historique `run`. Le protocole de la nouvelle commande `hedge-study` figure dans `protocole-avant-test.md` et `delta-110.md`.

**Question.** Can an arbitrage-constrained ARIMA framework for implied volatility surface dynamics improve out-of-sample option pricing and delta hedging under changing market regimes?

**Conclusion.** Sur ce marché, la modélisation du mouvement de la surface aide surtout à réévaluer une option après observation du mouvement de son future. Les résultats de couverture dépendent de la règle de delta. Le test principal ne démontre pas de supériorité simultanée et durable sur une IV inchangée et un delta Black-76. La prévision ex ante de prime ne bat pas de façon concluante la dernière prime. Aucune conclusion de rentabilité, de priorité scientifique ou de validité universelle ne découle de cette expérience.

## 1. Données et protocole temporel

Le fichier d'attribution identifie les jeux officiels, la licence et les transformations. Les 487 280 lignes du panel principal représentent des cotations, pas des transactions indépendantes. Les TX et TXO sont des contrats distincts. La couverture repose sur le future mensuel de même échéance que l'option. Les options sont européennes. Les montants publiés sont en points d'indice par option. Un point TXO représente 50 TWD et un point TX 200 TWD. Le nombre théorique de futures pour couvrir une option longue vaut donc moins le delta en points divisé par quatre. Les tests admettent des fractions de contrat.

1. Quarante réponses TAIFEX forment deux jeux disjoints de données brutes. Les 38 premières couvrent janvier 2018 à novembre 2026. Les deux dernières couvrent le 1er au 22 décembre 2026. Seule la séance régulière est retenue. Le mois d'échéance doit avoir six chiffres. Les archives sont décodées en CP950. Le troisième mercredi sert de calendrier mensuel, avec deux reports vérifiés sur TX au 30 janvier 2023 et au 23 février 2026.
2. Le sous-ensemble distribué exige des fourchettes positives non croisées, 1 à 100 jours calendaires restants et |log(K/F)| ≤ 0,19. Le prix et le future sont les milieux de fourchette. Les dernières cotations des deux marchés peuvent être asynchrones. Les clôtures TX séparées servent à calculer le rendement du contrat le plus proche coté aux deux dates, sans saut mécanique de roulement. Les 2 167 séances principales comprennent quatre séances sans carnet apparié. Une séance de limite de prix n'est pas sautée pour créer une paire fictive.
3. L'ajustement retient les options hors de la monnaie ou à la monnaie, entre 5 et 95 jours, volume positif, prix ≥ 2, spread ≤ max(2,5 points, 20 % du prix), spread du future ≤ max(9 points, 0,07 % de F), IV entre 2,5 % et 150 %. Si le carnet comporte moins de six observations, la surface précédente est conservée. Cela se produit dix fois sur le panel principal.
4. Les ouvertures testées ont une prime ≥ 5, un écart absolu de log-moneyness ≤ 0,085 et 7 à 90 jours restants. La séance suivante est distante de 1 à 5 jours calendaires et précède le règlement. Les prix de sortie portent exactement sur les mêmes série, strike et type. Les 27 081 ouvertures éligibles donnent 25 421 paires observables, dont 17 821 liquides à la sortie. La sélection de sortie sert à la mesure. Elle ne modifie pas les prévisions et les projections par date sont calculées avant cette sélection. La cohorte liquide réapplique les limites de spread et le volume positif à la sortie. Elle est conditionnée par une information ex post. La cohorte all_quotes conserve même les spreads de sortie très larges. Les 1 660 valeurs de sortie manquantes ne sont pas imputées dans les scores. Pour la seule cohérence de la grille conditionnelle, si F1 manque sur un nœud non évaluable, sa valeur auxiliaire suit le rendement du contrat proche.
5. Les paramètres de rendement et le seuil de stress sont fixés sur 2018–2021. Les poids et la correction de prix sont estimés sur 17 679 paires liquides de 2022–2023, avec date de sortie antérieure à 2024. L'évaluation principale va du 2 janvier 2024 au 30 novembre 2026. Les régressions roulantes se mettent à jour tous les 21 jours de marché, en utilisant uniquement les résultats déjà disponibles à la clôture du recalibrage.

## 2. Rendements, volatilité et risque

Sur le log du future chaîné, la spécification à deux régimes suit une ARIMA(1,1,0). L'état de Markov modifie le coefficient autorégressif, l'échelle du choc et l'intensité des sauts. La vraisemblance est calculée par filtrage avant. Les 768 configurations de la grille sont publiées dans likelihood.csv. L'optimum est discret. Les coefficients de la composante lente et de la composante rapide sont distincts.

Pour chaque vitesse i, la mise à jour utilisée vaut

    hᵢ,t+1 = (1 − pᵢ) v + (pᵢ − aᵢ) hᵢ,t + aᵢ [1 − g signe(eₜ)] eₜ²

Les paramètres a valent 0,125 et 0,022. Les valeurs sélectionnées de p valent 0,94 et 0,991, avec g = 0,65 et poids rapide = 0,72. Le résidu e est centré sur la partie autorégressive moyennée par les probabilités prédites. La variance de base v est le deuxième moment historique. Les deux récurrences sont communes aux régimes. Ce choix évite l'explosion du nombre de trajectoires latentes. Les paramètres p règlent la mémoire et ne constituent pas une démonstration de stationnarité stricte du processus complet.

La loi des innovations combine une normale standard et une normale de moyenne −1,30 et d'écart-type 1,65, puis centre et normalise le mélange. Le poids de la deuxième composante retenu vaut 11,5 %. Cela produit une asymétrie et des queues plus lourdes à variance égale qu'une gaussienne sur les zones de risque pertinentes. Le mélange fini conserve des moments exponentiels et ne revendique pas de loi de puissance asymptotique. Le nombre de sauts est min(Poisson(λ), 2), avec λ = 0,004 ou 0,016 par séance. Chaque saut a une moyenne logarithmique de −1,6 % et un écart-type de 2,1 %. Il y a ainsi 12 composantes conditionnelles. Les poids, les intensités et les paramètres fixes sont des choix de modélisation.

Le régime de stress est défini par la probabilité prédite du régime haut pour la séance suivante dépassant le 80e percentile d'apprentissage, environ 9,60 %. Une transition est un franchissement du seuil entre deux dates de décision. Il s'agit d'une classification interne, distincte d'une chronologie externe de crises.

## 3. Passage aux prix

Pour le diagnostic à un pas, les poids physiques πⱼ et les moyennes mⱼ de normales de variance vⱼ subissent une inclinaison exponentielle. L'inclinaison λ* vaut −4 par défaut. Sa sensibilité à zéro figure dans les résultats.

    qⱼ ∝ πⱼ exp(λ* mⱼ + ½ λ*² vⱼ)
    bⱼ = mⱼ + λ* vⱼ
    mⱼᴽ = bⱼ − log Σᵢ qᵢ exp(bᵢ + ½ vᵢ)

Ainsi Σ qⱼ exp(mⱼᴽ + vⱼ/2) = 1. Le défaut absolu maximal mesuré est de 6,67 × 10⁻¹⁶. Cette loi donne un indicateur de probabilité de baisse supérieure à 2 % parmi les régresseurs. Le choix d'inclinaison n'identifie pas la prime de risque de variance du marché. La loi de valorisation par échéance est portée séparément par les prix implicites calibrés. Aucune mesure dynamique unique reliant toutes les surfaces futures et le mélange auxiliaire n'est établie.

La surface lisse SSVI utilise trois variances instantanées à terme positives, sur 0–21, 21–50 et plus de 50 jours calendaires. Leur intégrale donne la variance totale à la monnaie θ. Pour k = log(K/F),

    φ(θ) = η / √[θ(1 + θ)]
    u = k φ(θ)
    w(k,θ) = θ/2 [1 + ρu + √(1 + 2ρu + u²)]

L'ajustement quotidien minimise une perte robuste de Cauchy sur les IV, pondérée selon le vega et la fourchette, avec régularisation vers une structure plate. La résolution de Gauss-Newton amortie emploie le jacobien analytique. Le vecteur prédit contient les logarithmes des trois volatilités à terme, ρ et η. La positivité de la pente de θ interdit une diminution de variance ATM. Le rapport (θφ)'/φ vaut 1/[2(1+θ)] et satisfait la condition calendaire de Gatheral et Jacquier. Les bornes |ρ| ≤ 0,975 et 0,008 ≤ η ≤ 1,39 impliquent θφ(1+|ρ|) < 4 et θφ²(1+|ρ|) ≤ 4, suffisantes pour l'absence d'arbitrage papillon. La prédiction et les scénarios sont ramenés dans ce domaine.

Chaque facteur dispose d'une référence ARIMA(1,1,1) approchée par régression avec innovations préliminaires estimées sur cinq retards. Le système hybride ajoute les retards croisés, les niveaux, les deux variances GJR, des effets asymétriques, la probabilité de queue et les interactions avec les probabilités de régime. Il s'agit d'un ARIMAX multivarié à coefficients dépendants du filtre, sans estimation conjointe par maximum de vraisemblance de toute la surface. La fenêtre est de 756 séances. Le mouvement du future et sa valeur absolue sont des covariables de scénario, bornées à ±7 % en log. Les variations prédites des facteurs sont bornées à ±0,6 avant pondération. Le mouvement réalisé est réservé au recalcul conditionnel. La prévision à la veille et le delta utilisent la quadrature de Gauss-Hermite à neuf nœuds par composante, soit 108 scénarios. Les variations simulées des futures sont parallèles.

## 4. Mesures et règles comparées

- **pre** estime la prime de la prochaine clôture sous la loi physique. Le concurrent iv intègre la même loi de rendement avec l'IV du contrat inchangée. Le concurrent mid conserve simplement la dernière prime.
- **cond** réévalue la prime au future observé le lendemain avec le temps résiduel effectif. Les options du lendemain ne participent pas au calcul. Le concurrent iv applique Black-76 à IV inchangée.
- **hedge** mesure l'erreur pour une option longue couverte par un future de même échéance. La référence black est le delta Black-76 du contrat à son IV actuelle. Le concurrent hw adapte la régression quadratique de Hull et White aux futures sur les 504 dernières séances, par type d'option. Il ne reproduit pas leur étude à l'identique.

Avec D = exp(−rT), C = D[F N(d₁) − K N(d₂)] et d₁,₂ = −k/√w ± √w/2. La fonction price fournit le delta total pour des paramètres SSVI constants et k variable, un gamma centré, le vega Black par unité de volatilité, le theta annualisé par différence centrée et le rho au taux à F fixé. Le theta à proximité d'une cassure de pente est une dérivée centrale conventionnelle. Le ratio de risque utilisant la quadrature est différent du delta analytique du prix SSVI.

    Y = Vₜ₊₁ − Vₜ exp(r Δt)
    erreur = Y − hₜ (Fₜ₊₁ − Fₜ)
    h* = Eₜᴾ[Y ΔF] / Eₜᴾ[ΔF²]

Le ratio h* minimise l'erreur quadratique de réplication sans constante. La validation choisit le coefficient de variation des facteurs α en minimisant la somme des deux MSE de prix normalisées par la référence IV. Puis elle choisit β pour la couverture à α fixé. Les valeurs obtenues sont α = 0,75 et β = 0,50. Le champ hedge_hybrid vaut (1−β) delta_Black + β h*. Le champ hedge_unshrunk conserve h*. Les concurrents ssvi et arima utilisent la même intégration avec respectivement facteurs fixes et ARIMA simple.

La variante opt réestime en validation des corrections ridge de la dernière prime, du prix à IV inchangée et du delta Black. La correction conditionnelle exploite notamment l'écart au prix de surface courant, la différence ARIMA contre surface figée et les interactions du mouvement avec le vega normalisé et le delta. La correction du hedge inclut le delta hybride et la variante Hull-White. La variante ablation réestime ces régressions en retirant les colonnes de prévision ARIMA et hybride. Elle conserve les autres contrôles y compris la loi physique commune. Elle mesure un apport marginal, sans isoler chaque composante du système. Les versions raw concernent les prix avant projection.

La projection quadratique porte sur les calls normalisés par DF, après conversion des puts par parité. Pour pre, le dénominateur utilise le future attendu sous P. Chaque fonction convexe par morceaux relie (0,1) et (2,5 ; 0), en coordonnées strike normalisé et prix normalisé. Les pentes restent dans [−1,0]. Aux nœuds de l'échéance longue, le call est au moins égal à la courbe courte interpolée. La convexité entre nœuds assure l'ordre sur le segment. Le solveur vérifie une tolérance normalisée de 10⁻⁸. Cette condition d'ordre calendaire suppose une normalisation par des forwards cohérents et un portage déterministe. Le contrôle de pre est une restriction de forme sur une prévision statistique.

La grille locale, protocole initial, relie directement les nœuds de chaque échéance. La plus grande correction conditionnelle y atteint 1 151,07 points sur le carnet complet avant filtrage de sortie. La grille commune, développée après ce constat, ajoute des nœuds libres sur l'union des strikes normalisés avec un poids de régularisation de 10⁻⁸ pour les nœuds manquants. La plus grande correction tombe à 66,56 points. Cette seconde spécification et le choix de présenter le delta hybride en complément de la correction sont exploratoires sur 2024–novembre 2026. Le contrôle de décembre emploie ces choix sans nouveau réglage des hyperparamètres. Les régressions causales continuent de se mettre à jour.

## 5. Incertitude et limites

Le gain est 100 × (1 − RMSE modèle / RMSE référence). Chaque paire a le même poids. Les intervalles à 95 % utilisent 3 000 rééchantillonnages circulaires de blocs de dix dates observables, trois pour décembre, graine 20261223. Les strikes d'une même date restent ensemble et les tirages sont identiques entre modèles. Les sous-groupes sont mesurés dans les mêmes tirages. Les intervalles sont ponctuels, sans correction de multiplicité ni réestimation des modèles dans chaque tirage. Les comparaisons par régime et les analyses secondaires sont exploratoires. Le décompte d'options ne remplace pas le nombre de séances indépendantes.

Les journées de stress sont surreprésentées dans la perte quadratique. En points de base du future, la RMSE conditionnelle locale passe de 11,28 à 11,30 alors que la grille commune donne 10,20. Les coûts illustratifs retirent au résultat long les demi-fourchettes du future à l'ouverture et à la clôture, pondérées par la valeur absolue du ratio, puis celles de l'option. La première demi-fourchette de l'option est capitalisée. Une RMSE après coûts peut baisser si la moyenne initiale est positive. Ces calculs ne mesurent ni profit certain ni qualité d'exécution. Frais, marge, fiscalité, discrétisation des quantités, glissement, impact, tailles disponibles et risque intrajournalier restent hors périmètre. Le taux continu plat de 1 % est une hypothèse, avec variantes 0 et 2,5 %. Rien ici ne valide la couverture jusqu'à l'échéance ou sur d'autres marchés.

## 6. Positionnement bibliographique

- [Gonçalves et Guidolin, Predictable Dynamics in the S&P 500 Index Options Implied Volatility Surface](https://fraser.stlouisfed.org/files/docs/publications/frbsl_wp/2005-010.pdf) établissent une démarche de prévision en deux étapes.
- [Bernales et Guidolin, 2014](https://www.sciencedirect.com/science/article/pii/S037842661400199X) étudient la prévision et sa valeur économique sur options d'actions.
- [Gatheral et Jacquier, Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646), théorèmes 4.1 et 4.2, fournissent les contraintes SSVI.
- [Heston et Nandi, A Closed-Form GARCH Option Valuation Model](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=210009) illustrent une valorisation GARCH structurée.
- [Hull et White, Optimal delta hedging for options, 2017](https://www.sciencedirect.com/science/article/pii/S0378426617301085) motivent la couverture qui tient compte de la réaction de volatilité.
- [Cohen, Reisinger et Wang, Arbitrage-free neural-SDE market models](https://arxiv.org/abs/2105.11053) distinguent les restrictions statiques et dynamiques sur les surfaces.
- [Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of Implied Volatility Surfaces](https://arxiv.org/abs/2607.29220) traite déjà de la séparation entre prévision et correction sous contraintes.
- [Spécifications TXO](https://www.taifex.com.tw/enl/eng2/tXO) et [spécifications TX](https://www.taifex.com.tw/enl/eng2/tX) documentent les produits.

La contribution évaluée ici est une combinaison logicielle et expérimentale sur TAIFEX, avec données ouvertes, comparaison sur les mêmes contrats et séparation de trois objectifs. Cette sélection de publications ne démontre aucune priorité mondiale.
