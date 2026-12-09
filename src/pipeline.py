"""
PRÉVISION++ — Pipeline de prévision de la demande.

Étapes :
  1. Contrôle et nettoyage des données (doublons, manquants, négatifs, ruptures).
  2. Backtest sur les 26 dernières semaines avec 3 modèles :
       - Naïf saisonnier (même semaine l'an dernier) ;
       - Holt-Winters (lissage exponentiel, tendance amortie, saisonnalité 52 sem.) ;
       - Régression (Ridge sur log-ventes : tendance, saisonnalité de Fourier,
         Ramadan, promotions planifiées, creux post-promo, montée en charge).
  3. KPI : Forecast Accuracy (1 - WMAPE) et Forecast Bias, par modèle, produit et mois.
  4. Analyse des écarts et attribution d'une cause probable.
  5. Alertes risques / opportunités, puis prévision des 13 prochaines semaines
     avec le meilleur modèle de chaque produit.
  6. Exports pour Power BI (CSV + Excel) et graphiques PNG.

Usage : python src/pipeline.py
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

RACINE = Path(__file__).resolve().parents[1]
DATA, SORTIES = RACINE / "data", RACINE / "outputs"
HORIZON_TEST = 26      # semaines de backtest
HORIZON_FUTUR = 13     # semaines de prévision future (un trimestre)
SAISON = 52
MODELES = ["Naïf saisonnier", "Holt-Winters", "Régression"]

# Seuils d'alerte (à ajuster en Demand Review)
SEUIL_BIAIS = 0.10
SEUIL_ACCURACY = 0.75
SEUIL_ECART = 0.25
SEUIL_VARIATION = 0.15


# --------------------------------------------------------------------------- KPI
def accuracy(reel, prevu) -> float:
    """Forecast Accuracy = 1 - WMAPE = 1 - somme|P - R| / somme R (bornée à 0)."""
    reel, prevu = np.asarray(reel, float), np.asarray(prevu, float)
    return max(0.0, 1 - np.abs(prevu - reel).sum() / reel.sum())


def biais(reel, prevu) -> float:
    """Forecast Bias = somme(P - R) / somme R. > 0 : surprévision, < 0 : sous-prévision."""
    reel, prevu = np.asarray(reel, float), np.asarray(prevu, float)
    return (prevu - reel).sum() / reel.sum()


def kpi(df: pd.DataFrame, cles) -> pd.DataFrame:
    return (df.groupby(cles)
              .apply(lambda g: pd.Series({
                  "reel": g.reel.sum(), "prevu": g.prevu.sum(),
                  "forecast_accuracy": accuracy(g.reel, g.prevu),
                  "forecast_bias": biais(g.reel, g.prevu)}), include_groups=False)
              .reset_index())


# ---------------------------------------------------------------- 1. QUALITÉ
def charger_et_nettoyer():
    ventes = pd.read_csv(DATA / "ventes_hebdo.csv", parse_dates=["semaine"])
    promos = pd.read_csv(DATA / "promotions.csv", parse_dates=["semaine"])
    produits = pd.read_csv(DATA / "produits.csv")
    cal = pd.read_csv(DATA / "calendrier.csv", parse_dates=["semaine"])

    rapport = {"lignes_brutes": len(ventes)}
    rapport["doublons"] = int(ventes.duplicated(["semaine", "code_produit"]).sum())
    ventes = ventes.drop_duplicates(["semaine", "code_produit"])
    rapport["valeurs_manquantes"] = int(ventes.ventes.isna().sum())
    rapport["valeurs_negatives"] = int((ventes.ventes < 0).sum())
    ventes.loc[ventes.ventes < 0, "ventes"] = np.nan  # erreurs de saisie -> à interpoler
    rapport["semaines_en_rupture"] = int(ventes.rupture.sum())

    ventes = ventes.sort_values(["code_produit", "semaine"])
    # Les manquants sont interpolés. La demande "non contrainte" (utilisée pour
    # l'apprentissage) remplace aussi les semaines de rupture par une interpolation,
    # car les ventes y sous-estiment la vraie demande.
    ventes["ventes"] = ventes.groupby("code_produit").ventes.transform(
        lambda s: s.interpolate(limit_direction="both")).round()
    ventes["demande"] = ventes.ventes.where(ventes.rupture == 0)
    ventes["demande"] = ventes.groupby("code_produit").demande.transform(
        lambda s: s.interpolate(limit_direction="both")).round()
    rapport["lignes_propres"] = len(ventes)

    qualite = pd.DataFrame(list(rapport.items()), columns=["controle", "valeur"])
    return ventes, promos, produits, cal, qualite


# ------------------------------------------------------------ 2. MODÈLES
def variables_explicatives(semaines, code, promos, cal, lancement):
    """Variables connues à l'avance, donc utilisables pour prévoir le futur."""
    X = pd.DataFrame(index=semaines)
    t = (semaines - pd.Timestamp("2023-01-02")).days / 7
    X["tendance"] = t / 52
    sem = semaines.isocalendar().week.to_numpy().astype(float)
    for k in (1, 2, 3):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * sem / SAISON)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * sem / SAISON)
    X["ramadan"] = cal.set_index("semaine").part_ramadan.reindex(semaines).fillna(0).to_numpy()
    remise = (promos[promos.code_produit == code].set_index("semaine").remise
              .reindex(semaines).fillna(0))
    X["remise"] = remise.to_numpy()
    X["post_promo"] = ((remise.shift(1).fillna(0) > 0) & (remise == 0)).astype(float).to_numpy()
    age = (semaines - pd.Timestamp(lancement)).days / 7 if lancement else t + 200
    X["montee_en_charge"] = np.log(np.clip(1 - np.exp(-(np.asarray(age) + 1) / 6), 0.05, 1))
    return X


def prevoir(serie: pd.Series, futur: pd.DatetimeIndex, code, promos, cal, lancement):
    """Renvoie un dict {modèle: prévisions} pour les semaines `futur`."""
    h = len(futur)
    y = serie.to_numpy(float)
    res = {}

    # Naïf saisonnier : même semaine il y a 52 semaines (sinon, moyenne des 4 dernières)
    if len(y) >= SAISON:
        res["Naïf saisonnier"] = np.array([y[len(y) - SAISON + (i % SAISON)] for i in range(h)])
    else:
        res["Naïf saisonnier"] = np.repeat(y[-4:].mean(), h)

    # Holt-Winters : il faut au moins 2 cycles complets, sinon Holt sans saisonnalité
    if len(y) >= 2 * SAISON:
        hw = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                  seasonal="mul", seasonal_periods=SAISON).fit()
    else:
        hw = ExponentialSmoothing(y, trend="add", damped_trend=True).fit()
    res["Holt-Winters"] = np.clip(hw.forecast(h), 0, None)

    # Régression : Ridge sur log(1 + demande)
    X = variables_explicatives(serie.index, code, promos, cal, lancement)
    Xf = variables_explicatives(futur, code, promos, cal, lancement)
    reg = Ridge(alpha=0.5).fit(X, np.log1p(y))
    res["Régression"] = np.expm1(reg.predict(Xf))

    return {m: np.round(np.clip(v, 0, None)) for m, v in res.items()}


# ------------------------------------------------------- 4. CAUSES DES ÉCARTS
def cause_probable(r) -> str:
    if r.rupture:
        return "Rupture de stock (ventes contraintes)"
    if r.remise > 0:
        return "Promotion (effet mal estimé)"
    if r.post_promo:
        return "Creux post-promotion"
    if r.ramadan > 0:
        return "Ramadan"
    if r.age_semaines < 26:
        return "Lancement produit"
    return "Variation de marché / aléatoire"


# --------------------------------------------------------------------- MAIN
def main() -> None:
    SORTIES.mkdir(exist_ok=True)
    ventes, promos, produits, cal, qualite = charger_et_nettoyer()
    lancements = produits.set_index("code_produit").date_lancement.to_dict()
    libelles = produits.set_index("code_produit").libelle.to_dict()

    semaines = np.sort(ventes.semaine.unique())
    coupure = pd.Timestamp(semaines[-HORIZON_TEST - 1])
    futur = pd.date_range(pd.Timestamp(semaines[-1]) + pd.Timedelta(weeks=1),
                          periods=HORIZON_FUTUR, freq="W-MON")

    backtest, prev_futur = [], []
    for code, g in ventes.groupby("code_produit"):
        g = g.set_index("semaine")
        lanc = lancements.get(code) if isinstance(lancements.get(code), str) else None
        train, test = g[g.index <= coupure], g[g.index > coupure]
        p = prevoir(train.demande, test.index, code, promos, cal, lanc)
        X = variables_explicatives(test.index, code, promos, cal, lanc)
        for m in MODELES:
            backtest.append(pd.DataFrame({
                "semaine": test.index, "code_produit": code, "modele": m,
                "reel": test.ventes.to_numpy(), "prevu": p[m],
                "rupture": test.rupture.to_numpy(), "remise": X.remise.to_numpy(),
                "post_promo": X.post_promo.to_numpy(), "ramadan": X.ramadan.to_numpy()}))
        # prévision future : réapprentissage sur tout l'historique
        pf = prevoir(g.demande, futur, code, promos, cal, lanc)
        for m in MODELES:
            prev_futur.append(pd.DataFrame({"semaine": futur, "code_produit": code,
                                            "modele": m, "prevu": pf[m]}))

    bt = pd.concat(backtest, ignore_index=True)
    bt["ecart"] = bt.prevu - bt.reel
    bt["ecart_pct"] = (bt.ecart / bt.reel).round(4)
    bt["mois"] = bt.semaine.dt.to_period("M").astype(str)

    # 3. KPI
    kpi_modele = kpi(bt, ["modele"]).sort_values("forecast_accuracy", ascending=False)
    kpi_produit = kpi(bt, ["code_produit", "modele"])
    kpi_mois = kpi(bt, ["mois", "modele"])
    meilleur = (kpi_produit.sort_values("forecast_accuracy", ascending=False)
                .groupby("code_produit").head(1).set_index("code_produit").modele)

    # 4. Écarts significatifs (meilleur modèle de chaque produit)
    sel = bt[bt.modele == bt.code_produit.map(meilleur)].copy()
    lanc_ts = pd.to_datetime(sel.code_produit.map(lancements))
    sel["age_semaines"] = ((sel.semaine - lanc_ts).dt.days / 7).fillna(999)
    ecarts = sel[sel.ecart_pct.abs() > SEUIL_ECART].copy()
    ecarts["cause_probable"] = ecarts.apply(cause_probable, axis=1)
    ecarts["libelle"] = ecarts.code_produit.map(libelles)
    causes = (ecarts.groupby("cause_probable")
              .agg(nb_semaines=("ecart", "size"), ecart_abs_total=("ecart", lambda e: e.abs().sum()))
              .sort_values("ecart_abs_total", ascending=False).reset_index())

    # 5. Alertes
    alertes = []
    for code, r in kpi_produit.set_index(["code_produit", "modele"]).iterrows():
        if code[1] != meilleur[code[0]]:
            continue
        c = code[0]
        if r.forecast_bias > SEUIL_BIAIS:
            alertes.append((c, "Risque", "Surprévision : risque de surstock",
                            f"Bias {r.forecast_bias:+.1%}"))
        if r.forecast_bias < -SEUIL_BIAIS:
            alertes.append((c, "Risque", "Sous-prévision : risque de rupture",
                            f"Bias {r.forecast_bias:+.1%}"))
        if r.forecast_accuracy < SEUIL_ACCURACY:
            alertes.append((c, "Risque", "Prévision peu fiable, à revoir en Demand Review",
                            f"Accuracy {r.forecast_accuracy:.1%}"))

    pf = pd.concat(prev_futur, ignore_index=True)
    pf_best = pf[pf.modele == pf.code_produit.map(meilleur)].copy()
    hist = ventes.set_index(["code_produit", "semaine"]).ventes
    for c, g in pf_best.groupby("code_produit"):
        an_dernier = [hist.get((c, s - pd.Timedelta(weeks=52)), np.nan) for s in g.semaine]
        base = np.nansum(an_dernier)
        if base > 0 and not np.isnan(an_dernier).any():
            var = g.prevu.sum() / base - 1
            if var > SEUIL_VARIATION:
                alertes.append((c, "Opportunité", "Hausse attendue sur 13 semaines : sécuriser l'approvisionnement",
                                f"{var:+.1%} vs même période N-1"))
            elif var < -SEUIL_VARIATION:
                alertes.append((c, "Risque", "Baisse attendue sur 13 semaines : ajuster les achats",
                                f"{var:+.1%} vs même période N-1"))
        semaines_promo = int((variables_explicatives(g.semaine.pipe(pd.DatetimeIndex), c, promos, cal, None).remise > 0).sum())
        if semaines_promo:
            alertes.append((c, "Opportunité", "Promotion planifiée sur l'horizon : à valider avec Sales/Marketing",
                            f"{semaines_promo} semaine(s) de promo"))
    ram_futur = cal[(cal.semaine.isin(futur)) & (cal.part_ramadan > 0)]
    if len(ram_futur):
        alertes.append(("TOUS", "Opportunité", "Ramadan dans l'horizon : pic attendu sur les jus, baisse sur l'énergétique",
                        f"à partir de la semaine du {ram_futur.semaine.min():%d/%m/%Y}"))
    alertes = pd.DataFrame(alertes, columns=["code_produit", "type", "message", "detail"])
    alertes["libelle"] = alertes.code_produit.map(libelles).fillna("Tous les produits")

    # 6. Exports
    pf_best["libelle"] = pf_best.code_produit.map(libelles)
    exports = {
        "qualite_donnees": qualite, "backtest": bt, "kpi_par_modele": kpi_modele,
        "kpi_par_produit": kpi_produit, "kpi_par_mois": kpi_mois,
        "ecarts_significatifs": ecarts.drop(columns=["age_semaines"]),
        "causes_ecarts": causes, "alertes": alertes,
        "prevision_13_semaines": pf_best, "produits": produits,
        "historique": ventes,
    }
    with pd.ExcelWriter(SORTIES / "prevision_plus_plus.xlsx") as xl:
        for nom, df in exports.items():
            df.to_csv(SORTIES / f"{nom}.csv", index=False)
            df.to_excel(xl, sheet_name=nom[:31], index=False)

    graphiques(bt, kpi_modele, ventes, pf_best, causes, coupure)

    # Résumé console
    print("\n=== Qualité des données ===")
    print(qualite.to_string(index=False))
    print("\n=== KPI par modèle (backtest 26 semaines) ===")
    print(kpi_modele.assign(forecast_accuracy=lambda d: d.forecast_accuracy.map("{:.1%}".format),
                            forecast_bias=lambda d: d.forecast_bias.map("{:+.1%}".format))
          [["modele", "forecast_accuracy", "forecast_bias"]].to_string(index=False))
    print("\n=== Meilleur modèle par produit ===")
    print(meilleur.to_string())
    print("\n=== Causes des écarts significatifs ===")
    print(causes.to_string(index=False))
    print(f"\n=== {len(alertes)} alertes ===")
    print(alertes[["code_produit", "type", "message", "detail"]].to_string(index=False))


def graphiques(bt, kpi_modele, ventes, pf_best, causes, coupure):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    couleurs = {"Naïf saisonnier": "#9ca3af", "Holt-Winters": "#3b6ea5", "Régression": "#f97316"}

    # KPI par modèle
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    k = kpi_modele.set_index("modele").loc[MODELES]
    ax[0].bar(k.index, k.forecast_accuracy * 100, color=[couleurs[m] for m in k.index])
    ax[0].set_title("Forecast Accuracy (%)"); ax[0].set_ylim(0, 100)
    for i, v in enumerate(k.forecast_accuracy * 100):
        ax[0].text(i, v + 1.5, f"{v:.1f}", ha="center")
    ax[1].bar(k.index, k.forecast_bias * 100, color=[couleurs[m] for m in k.index])
    ax[1].axhline(0, color="black", lw=.8); ax[1].set_title("Forecast Bias (%)")
    lim = max(5, np.abs(k.forecast_bias).max() * 100 * 1.6)
    ax[1].set_ylim(-lim, lim)
    for i, v in enumerate(k.forecast_bias * 100):
        ax[1].text(i, v + (lim * .06 if v >= 0 else -lim * .12), f"{v:+.1f}", ha="center")
    fig.suptitle("Backtest sur 26 semaines, 10 produits", fontweight="bold")
    fig.tight_layout(); fig.savefig(SORTIES / "kpi_modeles.png"); plt.close(fig)

    # Prévu vs réel pour 2 produits
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, code in zip(axes, ["SKU05", "SKU03"]):
        h = ventes[(ventes.code_produit == code) & (ventes.semaine > coupure - pd.Timedelta(weeks=78))]
        ax.plot(h.semaine, h.ventes, color="black", lw=1.4, label="Réel")
        for m in MODELES:
            d = bt[(bt.code_produit == code) & (bt.modele == m)]
            ax.plot(d.semaine, d.prevu, color=couleurs[m], lw=1.4, label=m)
        f = pf_best[pf_best.code_produit == code]
        ax.plot(f.semaine, f.prevu, color="#16a34a", lw=1.8, ls="--", label="Prévision 13 sem.")
        ax.axvline(coupure, color="#6b7280", ls=":", lw=1)
        ax.set_title(f"{code} · {f.libelle.iloc[0]}", loc="left", fontweight="bold")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(SORTIES / "prevu_vs_reel.png"); plt.close(fig)

    # Causes des écarts
    fig, ax = plt.subplots(figsize=(8, 3.4))
    c = causes.sort_values("ecart_abs_total")
    ax.barh(c.cause_probable, c.ecart_abs_total, color="#3b6ea5")
    ax.set_title("Écarts > 25 % : volume d'écart par cause probable", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(SORTIES / "causes_ecarts.png"); plt.close(fig)


if __name__ == "__main__":
    main()
