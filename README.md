# PRÉVISION++ — Prévision de la demande et Demand Review (S&OP)

**PRÉVISION++** est une application de **Demand Planning**. On importe un fichier de ventes, et l'application :
- compare trois modèles de prévision ;
- mesure la **Forecast Accuracy** et le **Forecast Bias** ;
- explique les écarts entre prévu et réel ;
- signale les risques et les opportunités ;
- permet de valider une **prévision consensus** en Demand Review.

Elle fonctionne sur de vraies données (export de caisse, d'ERP ou fichier Excel) et sur un jeu de démonstration intégré.

![Vue d'ensemble](docs/apercu_ensemble.png)

## Lancer l'application

**Sous Windows :** double-cliquez sur **`Lancer PREVISION++.bat`**. La première fois, les composants s'installent tout seuls (quelques minutes). L'application s'ouvre ensuite dans le navigateur à l'adresse `http://localhost:8501`. Laissez la fenêtre noire ouverte pendant l'utilisation.

**Autres systèmes :**
```bash
pip install -r requirements.txt
streamlit run app.py
```

Prérequis : Python 3.10 ou plus récent ([python.org](https://www.python.org/downloads/), cocher « Add python.exe to PATH »).

## Utilisation

1. **Données** (menu de gauche) : importez votre fichier Excel ou CSV, ou choisissez *Données de démonstration*.
2. **Paramètres** : nombre de semaines à prévoir, semaines de test et seuils d'alerte.
3. **Lancer la prévision**, puis parcourez les onglets :

| Onglet | Contenu |
|---|---|
| Vue d'ensemble | Accuracy, Bias, comparaison des modèles, accuracy par mois, synthèse par produit |
| Prévu vs réel | Historique, prévisions des 3 modèles sur la période de test, prévision future, par produit |
| Écarts | Semaines à fort écart et leur cause probable : rupture, promotion, Ramadan, lancement… |
| Demand Review | Alertes ; ajustement de la prévision par produit, avec commentaire, puis validation du consensus |
| Qualité des données | Doublons, valeurs manquantes ou négatives, ruptures corrigées |
| Historique | Analyses passées et prévisions validées (base SQLite locale) |
| Exports | Classeur Excel complet pour Excel ou Power BI, prévision en CSV |

![Prévu vs réel](docs/apercu_produit.png)

### Format du fichier
Minimum 3 colonnes : `date`, `produit`, `quantite`, avec une ligne par vente, par jour ou par semaine. Les noms courants sont reconnus (Date, Jour, Article, Code, SKU, Qté, Quantité, Ventes…). Un modèle Excel est téléchargeable depuis l'application.

Feuilles facultatives :
- `produits` : libellé, date de lancement ;
- `promotions` : produit, date_debut, date_fin, remise ;
- `ruptures` : produit, date.

Renseigner les promotions améliore nettement la précision.

L'application gère automatiquement :
- le regroupement par semaine ;
- la semaine en cours incomplète ;
- les semaines sans vente ;
- les doublons et les valeurs négatives ;
- la détection des lancements ;
- le Ramadan de 2019 à 2030.

Il faut au moins 12 semaines d'historique. Avec 2 ans ou plus, la saisonnalité est bien captée.

## Méthode

**Nettoyage.** Les ruptures de stock sont remplacées par une estimation de la *demande non contrainte* : une vente perdue n'est pas une baisse de la demande.

**Modèles**, testés en backtest sur les dernières semaines (apprentissage sur le passé, test sur des semaines jamais vues). Le plus juste est retenu pour chaque produit :
1. **Naïf saisonnier** : même semaine l'an dernier. C'est la référence à battre.
2. **Holt-Winters** : lissage exponentiel, tendance amortie, saisonnalité de 52 semaines.
3. **Régression** (Ridge sur log-ventes) : tendance, saisonnalité de Fourier, Ramadan, remises promotionnelles planifiées, creux post-promo, montée en charge des nouveaux produits.

**Indicateurs.**
- Forecast Accuracy = 1 − Σ|Prévu − Réel| / Σ Réel
- Forecast Bias = Σ(Prévu − Réel) / Σ Réel. Positif = surprévision (surstock), négatif = sous-prévision (rupture).

## Résultats sur les données de démonstration

Les données de démonstration sont **synthétiques**. Elles simulent un distributeur de boissons en Algérie : saisonnalité estivale, Ramadan à dates mobiles, promotions, un lancement produit, des ruptures.

| Modèle | Forecast Accuracy | Forecast Bias |
|---|---|---|
| Naïf saisonnier | 80,5 % | −1,3 % |
| Holt-Winters | 80,6 % | −1,2 % |
| **Régression** | **89,8 %** | −1,3 % |

- Intégrer **promotions et Ramadan** fait gagner environ 9 points d'accuracy. Les modèles purement historiques recopient les promotions de l'an dernier aux mauvaises dates.
- Le **nouveau produit** reste difficile à prévoir (72 %, biais de −23 %). Il est signalé en Demand Review.
- La première cause des forts écarts est la **rupture de stock**, un sujet de Supply Review plus que de prévision.

![Demand Review](docs/apercu_review.png)

## Ligne de commande (automatisation)

```bash
python src/pipeline.py                                   # démonstration -> outputs/
python src/pipeline.py --fichier mes_ventes.xlsx         # vos données   -> resultats/
python src/pipeline.py --modele                          # crée le modèle Excel
```
Options : `--horizon 13`, `--test 26`, `--top 50`, `--sorties dossier`. Le guide [Power BI](powerbi/GUIDE_POWERBI.md) explique comment construire un tableau de bord à partir du classeur exporté.

## Structure

```
app.py                    application (interface Streamlit)
Lancer PREVISION++.bat    lanceur Windows
src/moteur.py             calculs : nettoyage, modèles, KPI, écarts, alertes
src/chargement.py         lecture des fichiers Excel / CSV
src/base.py               historique SQLite (analyses, prévisions validées)
src/pipeline.py           version ligne de commande
src/generer_donnees.py    génération des données de démonstration
data/                     données de démonstration
outputs/                  résultats de la démonstration
powerbi/                  guide Power BI et mesures DAX
```

**Confidentialité :** `donnees_reelles/`, `resultats/` et `prevision.db` sont exclus de Git. Les données réelles restent sur le poste de l'utilisateur.

---
Auteur : **Tarek Abdelaziz LEDRA**, ingénieur en Recherche Opérationnelle · [Portfolio](https://tarek-ledra-portfolio.netlify.app) · [GitHub](https://github.com/tarek1921)
