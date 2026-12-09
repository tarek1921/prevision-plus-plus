# Tableau de bord Power BI — PRÉVISION++

Source : `outputs/prevision_plus_plus.xlsx` pour la démonstration, ou `resultats/prevision_plus_plus.xlsx` pour vos propres données (Accueil > Obtenir des données > Classeur Excel). Après un nouveau calcul, il suffit de cliquer sur **Actualiser** dans Power BI.
Tables à charger : `backtest`, `kpi_par_produit`, `ecarts_significatifs`, `causes_ecarts`, `alertes`, `prevision_13_semaines` (le nombre suit l'option `--horizon`), `historique`, `produits`, `qualite_donnees`.

## Modèle de données
- `produits[code_produit]` (1) → (*) `backtest`, `historique`, `prevision_13_semaines`, `alertes`, `ecarts_significatifs`.
- Ajouter une table Calendrier :
  ```DAX
  Calendrier = CALENDAR(DATE(2023,1,1), DATE(2027,3,31))
  ```
  puis la relier à `semaine` dans `backtest`, `historique` et `prevision_13_semaines`.

## Mesures DAX (table `backtest`)
```DAX
Réel = SUM(backtest[reel])
Prévu = SUM(backtest[prevu])
Écart = [Prévu] - [Réel]

Forecast Accuracy =
MAX(0, 1 - DIVIDE(SUMX(backtest, ABS(backtest[prevu] - backtest[reel])), [Réel]))

Forecast Bias = DIVIDE([Prévu] - [Réel], [Réel])

Statut Bias =
SWITCH(TRUE(),
    [Forecast Bias] >  0.10, "Surprévision",
    [Forecast Bias] < -0.10, "Sous-prévision",
    "OK")

Nb alertes risque = CALCULATE(COUNTROWS(alertes), alertes[type] = "Risque")
```
Formats : `Forecast Accuracy` et `Forecast Bias` en pourcentage avec 1 décimale.

## Pages proposées

1. **Vue d'ensemble** : cartes Accuracy, Bias et Nb alertes risque ; histogramme de l'accuracy par modèle ; segment `modele` (sélection unique, par défaut « Régression »).
2. **Prévu vs Réel** : courbe `semaine` × (Réel, Prévu), segments produit et modèle ; matrice produit × mois avec Accuracy en mise en forme conditionnelle (rouge < 75 %, vert > 90 %).
3. **Écarts et causes** : barres `causes_ecarts` ; tableau `ecarts_significatifs` (semaine, produit, réel, prévu, écart %, cause probable).
4. **Demand Review** : tableau `alertes` coloré par `type` (Risque en rouge, Opportunité en vert) ; courbe `historique` + `prevision_13_semaines` par produit.
5. **Qualité des données** : tableau `qualite_donnees` (doublons, manquants, négatifs, ruptures corrigés).

Astuce : publier le rapport sur Power BI Service ou exporter les pages en PDF, puis ajouter des captures dans le README GitHub.
