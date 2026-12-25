# Étude de réplication historique Better-ARIMA 1.1.0

Plan interne du 23 décembre 2026, établi avant calcul des pertes 2008–2017. Il ne constitue pas un préenregistrement externe. Les données brutes ont été téléchargées, les dates d’échéance et le nombre de cotations disponibles ont été contrôlés. La conception de cette règle a utilisé les résultats 2018–novembre 2026, y compris le panel déjà exploré, et la période ancienne 2002–2007. Les résultats de décembre 2026 de la version 1.0.1 sont connus. Aucun de ces résultats ne fournit un second test vierge.

## Hypothèses et échantillon

- Un seul candidat principal, adaptive du fichier hedge_rule.py. Les choix numériques, y compris α = 0,75, sont fixés sur les données de développement. Aucune règle alternative ne le remplace après lecture du test. Le protocole transpose une spécification conçue sur des années plus récentes à une époque antérieure. Il évalue un transfert historique et ne simule pas une décision de recherche prise en 2007.
- Panel réservé de 2008 à 2017, mois complets, hors dernière ouverture sans sortie. TXO hors de la monnaie, entre 7 et 90 jours, future TX de même échéance, horizon d’une séance, conventions de la version 1.0.1. Filtre de régime et seuil sur 2002–2005. Régressions causales mises à jour dès 2006. Données 2006–2007 disponibles pour initialiser la couverture. Si le calendrier réel est inattendu, les calculs du nouveau delta emploient une hypothèse calendaire connue à la décision. Les pertes utilisent la durée effective.
- Critère principal identique au test original, RMSE en points des paires liquides, par contrat, quantité théorique fractionnaire, avant coûts. La liquidité de sortie est une condition ex post. Conserver aussi les résultats sur toutes les paires observées et décrire les données manquantes.
- Deux références principales sur exactement les mêmes paires, Black-76 à IV du contrat et adaptation de Hull–White avec estimation glissante sur 504 séances, séparée par type, mise à jour toutes les 21 séances. Les références additionnelles et les variantes par retrait sont descriptives.

## Décision

Grand échantillon, sous dépendance temporelle suffisamment faible. Pour chaque référence, agréger par date les différences de pertes quadratiques (référence moins adaptive). Tester la supériorité à droite par différence moyenne avec variance de long terme de Newey–West à neuf retards, pondération de Bartlett. Utiliser Holm à 5 % pour les deux valeurs p unilatérales. Calculer en parallèle des intervalles ponctuels à 95 % du gain relatif de RMSE par bootstrap circulaire de blocs de dix dates, 19 999 réplications, graine 20261223, en conservant les strikes d’une date ensemble. Les dates avec une paire observable mais sans paire liquide restent dans le calendrier de rééchantillonnage.

Pour une référence, exiger à la fois p corrigée strictement inférieure à 0,05 et borne inférieure strictement positive. Pour revendiquer la double supériorité, exiger les deux succès sur le panel réservé. Publier les deux résultats même en cas d’échec. Aucune combinaison de périodes, substitution de variante, augmentation du nombre de tirages ou sélection de régime ne peut valider ce critère à sa place.

## Sensibilités descriptives

Blocs de 5 et 20 séances, coûts de fourchette, lots entiers, toutes sorties observables, poids égal par date, points de base, retraits de dates et années, ventilation par régime. Les tests modernes sont exploratoires. Les paramètres ne sont pas réestimés dans les tirages. Une étude prospective requiert une séquence future jamais examinée et un protocole daté avant sa collecte.
