# PRÉVISION++ — Prévision de la demande et pilotage S&OP

Projet de **Demand Planning** de bout en bout. Il prévoit les ventes hebdomadaires de 10 références de boissons, compare trois modèles, suit la **Forecast Accuracy** et le **Forecast Bias**, explique les écarts entre prévu et réel, puis produit des alertes de risques et d'opportunités pour une réunion **Demand Review**.

> Les données sont **synthétiques**. Elles simulent un distributeur de boissons en Algérie, avec la saisonnalité estivale, le **Ramadan à dates mobiles**, les promotions, un lancement produit et des ruptures de stock. Aucune donnée d'entreprise réelle n'est utilisée.

![Prévu vs réel](outputs/prevu_vs_reel.png)

## Ce que fait le projet

| Étape | Question métier | Fichier de sortie |
|---|---|---|
| 1. Qualité des données | Les données de planification sont-elles fiables ? | `qualite_donnees.csv` |
| 2. Prévisions (3 modèles) | Quelle sera la demande ? | `backtest.csv`, `prevision_13_semaines.csv` |
| 3. KPI | Nos prévisions sont-elles justes et non biaisées ? | `kpi_par_modele.csv`, `kpi_par_produit.csv`, `kpi_par_mois.csv` |
| 4. Analyse des écarts | Pourquoi le réel s'écarte-t-il du prévu ? | `ecarts_significatifs.csv`, `causes_ecarts.csv` |
| 5. Alertes | Quels risques et opportunités remonter en Demand Review ? | `alertes.csv` |
| 6. Tableau de bord | Comment le présenter ? | `prevision_plus_plus.xlsx` + [guide Power BI](powerbi/GUIDE_POWERBI.md) |

## Méthode

**Nettoyage.** Le pipeline supprime les doublons. Les valeurs négatives (erreurs de saisie) et manquantes sont interpolées. Les semaines de **rupture de stock** sont remplacées par une estimation de la *demande non contrainte*, parce qu'une vente perdue n'est pas une baisse de la demande.

**Modèles comparés**, avec un backtest sur les 26 dernières semaines (apprentissage sur le passé, test sur des semaines jamais vues) :
1. **Naïf saisonnier** : même semaine l'an dernier. C'est la référence à battre.
2. **Holt-Winters** : lissage exponentiel avec tendance amortie et saisonnalité de 52 semaines.
3. **Régression** (Ridge sur log-ventes) : tendance, saisonnalité de Fourier, part de Ramadan dans la semaine, **remise promotionnelle planifiée**, creux post-promo et courbe de montée en charge des nouveaux produits. Ces variables représentent l'information commerciale (promos, lancements, calendrier) qu'on intègre à la prévision statistique.

**Indicateurs.**
- Forecast Accuracy = 1 − WMAPE = 1 − Σ|Prévu − Réel| / Σ Réel
- Forecast Bias = Σ(Prévu − Réel) / Σ Réel. Positif = surprévision (risque de surstock), négatif = sous-prévision (risque de rupture).

## Résultats

| Modèle | Forecast Accuracy | Forecast Bias |
|---|---|---|
| Naïf saisonnier | 80,5 % | −1,3 % |
| Holt-Winters | 80,6 % | −1,2 % |
| **Régression** | **89,8 %** | −1,3 % |

![KPI](outputs/kpi_modeles.png)

**Enseignements**
- Intégrer les **promotions et le Ramadan** fait gagner environ **9 points d'accuracy**. Les modèles purement historiques recopient les promotions de l'an dernier aux mauvaises dates, et le Ramadan avance d'environ 11 jours chaque année.
- Le **nouveau produit (SKU10, Jus Mangue)** reste difficile à prévoir : 72 % d'accuracy et un biais de −23 %, donc un risque de rupture. Il faut le suivre de près en Demand Review et compléter la prévision avec des produits analogues ou l'avis des commerciaux.
- La première cause d'écarts forts est la **rupture de stock** : là, c'est le réel qui est faux, pas la prévision. Le problème relève de la Supply Review.

![Causes des écarts](outputs/causes_ecarts.png)

## Lancer le projet (démonstration)

```bash
pip install -r requirements.txt
python src/generer_donnees.py   # crée data/*.csv
python src/pipeline.py          # crée outputs/*.csv, .xlsx, .png
```

## Utiliser vos propres données

Le programme fonctionne aussi sur de vraies ventes : un export de caisse, d'ERP ou un fichier Excel tenu à la main.

1. **Préparez un fichier** Excel ou CSV avec au minimum 3 colonnes : `date`, `produit`, `quantite`. Une ligne par vente, par jour ou par semaine : le programme regroupe lui-même par semaine. Les noms de colonnes courants sont reconnus (Date, Jour, Article, Code, SKU, Qté, Quantité, Ventes…).
   Pour partir d'un modèle :
   ```bash
   python src/pipeline.py --modele      # crée modele_mes_donnees.xlsx
   ```
   Feuilles facultatives : `produits` (libellé, date de lancement), `promotions` (produit, date_debut, date_fin, remise) et `ruptures` (produit, date). Plus vous renseignez de promotions, plus la régression est précise.
2. **Lancez** :
   ```bash
   python src/pipeline.py --fichier donnees_reelles/mes_ventes.xlsx
   ```
   Sous Windows, vous pouvez aussi **glisser le fichier sur `lancer_prevision.bat`**.
3. **Résultats** dans `resultats/` : le même classeur Excel, les mêmes CSV et graphiques que la démonstration, prêts pour Power BI.

Options : `--horizon 8` (semaines à prévoir, 13 par défaut), `--test 13` (semaines de backtest), `--top 50` (les 50 produits les plus vendus seulement), `--sorties autre_dossier`.

Ce que le programme gère automatiquement :
- dates au format JJ/MM/AAAA ;
- semaine en cours incomplète, retirée de l'analyse ;
- semaines sans vente, comptées comme 0 ;
- doublons et valeurs négatives ;
- produits récents, détectés comme lancements ;
- Ramadan de 2019 à 2030.

Il faut au moins 12 semaines d'historique. Avec 2 ans ou plus, la saisonnalité est bien captée.

> **Confidentialité** : les dossiers `donnees_reelles/` et `resultats/` sont exclus de Git (`.gitignore`). Les données d'un client ou d'un employeur ne partent donc jamais sur GitHub.

## Structure

```
data/       ventes_hebdo, promotions, calendrier (Ramadan), produits
src/        generer_donnees.py, pipeline.py, chargement.py (lecture de vos fichiers)
outputs/    résultats de la démonstration (CSV + Excel pour Power BI, graphiques PNG)
resultats/  résultats sur VOS données (non publié)
lancer_prevision.bat   lanceur Windows (glisser-déposer un fichier)
powerbi/    guide de construction du tableau de bord et mesures DAX
```

## Pistes d'amélioration
- Backtest glissant (plusieurs origines) plutôt qu'une coupure unique.
- Modèles supplémentaires : SARIMAX, gradient boosting global, Prophet.
- Prévision par analogie pour les lancements de produits.
- Prise en compte de l'Aïd et des vacances scolaires dans le calendrier.

---
Auteur : **Tarek Abdelaziz LEDRA**, ingénieur en Recherche Opérationnelle · [Portfolio](https://tarek-ledra-portfolio.netlify.app) · [GitHub](https://github.com/tarek1921)
