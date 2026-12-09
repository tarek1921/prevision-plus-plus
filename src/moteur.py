"""
PRÉVISION++ — Moteur de calcul (sans interface).

Utilisé par l'application (app.py) et par la ligne de commande (src/pipeline.py).

  analyser(...) :
    1. nettoie les données (manquants, négatifs, ruptures -> demande non contrainte) ;
    2. backtest des 3 modèles (naïf saisonnier, Holt-Winters, régression) ;
    3. KPI : Forecast Accuracy (1 - WMAPE) et Forecast Bias ;
    4. écarts significatifs et cause probable ;
    5. alertes risques / opportunités ;
    6. prévision future avec le meilleur modèle de chaque produit.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from chargement import ErreurDonnees, part_ramadan

warnings.filterwarnings("ignore")

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
SAISON = 52
MODELES = ["Naïf saisonnier", "Holt-Winters", "Régression"]
MIN_SEMAINES = 12
SEUILS_DEFAUT = {"biais": 0.10, "accuracy": 0.75, "ecart": 0.25, "variation": 0.15}


# --------------------------------------------------------------------------- KPI
def accuracy(reel, prevu) -> float:
    """Forecast Accuracy = 1 - WMAPE = 1 - somme|P - R| / somme R (bornée à 0)."""
    reel, prevu = np.asarray(reel, float), np.asarray(prevu, float)
    if reel.sum() <= 0:
        return np.nan
    return max(0.0, 1 - np.abs(prevu - reel).sum() / reel.sum())


def biais(reel, prevu) -> float:
    """Forecast Bias = somme(P - R) / somme R. > 0 : surprévision, < 0 : sous-prévision."""
    reel, prevu = np.asarray(reel, float), np.asarray(prevu, float)
    if reel.sum() <= 0:
        return np.nan
    return (prevu - reel).sum() / reel.sum()


def kpi(df: pd.DataFrame, cles) -> pd.DataFrame:
    return (df.groupby(cles)
              .apply(lambda g: pd.Series({
                  "reel": g.reel.sum(), "prevu": g.prevu.sum(),
                  "forecast_accuracy": accuracy(g.reel, g.prevu),
                  "forecast_bias": biais(g.reel, g.prevu)}), include_groups=False)
              .reset_index())


# ------------------------------------------------------------- DONNÉES DÉMO
def charger_demo():
    ventes = pd.read_csv(DATA / "ventes_hebdo.csv", parse_dates=["semaine"])
    promos = pd.read_csv(DATA / "promotions.csv", parse_dates=["semaine"])
    produits = pd.read_csv(DATA / "produits.csv")
    cal = pd.read_csv(DATA / "calendrier.csv", parse_dates=["semaine"])
    stats = {"lignes_brutes": len(ventes),
             "doublons": int(ventes.duplicated(["semaine", "code_produit"]).sum()),
             "valeurs_manquantes": int(ventes.ventes.isna().sum()),
             "valeurs_negatives": int((ventes.ventes < 0).sum())}
    ventes = ventes.drop_duplicates(["semaine", "code_produit"])
    ventes.loc[ventes.ventes < 0, "ventes"] = np.nan
    return ventes, promos, produits, cal, [], stats


# ---------------------------------------------------------------- NETTOYAGE
def nettoyer(ventes: pd.DataFrame, stats: dict):
    ventes = ventes.sort_values(["code_produit", "semaine"]).copy()
    # Manquants interpolés. La demande "non contrainte" (apprentissage) remplace aussi
    # les semaines de rupture, car les ventes y sous-estiment la vraie demande.
    ventes["ventes"] = ventes.groupby("code_produit").ventes.transform(
        lambda s: s.interpolate(limit_direction="both")).fillna(0).round()
    ventes["demande"] = ventes.ventes.where(ventes.rupture == 0)
    ventes["demande"] = ventes.groupby("code_produit").demande.transform(
        lambda s: s.interpolate(limit_direction="both")).fillna(ventes.ventes).round()
    rapport = dict(stats)
    rapport["semaines_en_rupture"] = int(ventes.rupture.sum())
    rapport["produits"] = ventes.code_produit.nunique()
    rapport["semaines_historique"] = ventes.semaine.nunique()
    rapport["premiere_semaine"] = f"{ventes.semaine.min():%d/%m/%Y}"
    rapport["derniere_semaine"] = f"{ventes.semaine.max():%d/%m/%Y}"
    qualite = pd.DataFrame([(k, str(v)) for k, v in rapport.items()], columns=["controle", "valeur"])
    return ventes, qualite


# ------------------------------------------------------------------ MODÈLES
def variables_explicatives(semaines, code, promos, cal, lancement, origine):
    """Variables connues à l'avance, donc utilisables pour prévoir le futur."""
    semaines = pd.DatetimeIndex(semaines)
    X = pd.DataFrame(index=semaines)
    t = np.asarray((semaines - origine).days / 7, float)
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
    age = np.asarray((semaines - pd.Timestamp(lancement)).days / 7, float) if lancement else t + 200
    X["montee_en_charge"] = np.log(np.clip(1 - np.exp(-(age + 1) / 6), 0.05, 1))
    return X


def prevoir(serie: pd.Series, futur, code, promos, cal, lancement, origine):
    """Renvoie un dict {modèle: prévisions} pour les semaines `futur`."""
    h = len(futur)
    y = serie.to_numpy(float)
    moyenne = np.repeat(y[-4:].mean() if len(y) else 0.0, h)
    res = {}

    # Naïf saisonnier : même semaine il y a 52 semaines (sinon, moyenne des 4 dernières)
    if len(y) >= SAISON:
        res["Naïf saisonnier"] = np.array([y[len(y) - SAISON + (i % SAISON)] for i in range(h)])
    else:
        res["Naïf saisonnier"] = moyenne

    # Holt-Winters : 2 cycles complets requis, sinon Holt sans saisonnalité
    try:
        if len(y) >= 2 * SAISON:
            saison = "mul" if (y > 0).all() else "add"
            hw = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                      seasonal=saison, seasonal_periods=SAISON).fit()
        elif len(y) >= 6:
            hw = ExponentialSmoothing(y, trend="add", damped_trend=True).fit()
        else:
            raise ValueError
        res["Holt-Winters"] = hw.forecast(h)
    except Exception:
        res["Holt-Winters"] = moyenne

    # Régression : Ridge sur log(1 + demande)
    try:
        if len(y) < 6:
            raise ValueError
        X = variables_explicatives(serie.index, code, promos, cal, lancement, origine)
        Xf = variables_explicatives(futur, code, promos, cal, lancement, origine)
        reg = Ridge(alpha=0.5).fit(X, np.log1p(np.clip(y, 0, None)))
        res["Régression"] = np.expm1(reg.predict(Xf))
    except Exception:
        res["Régression"] = moyenne

    return {m: np.round(np.clip(np.nan_to_num(np.asarray(v, float)), 0, None)) for m, v in res.items()}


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


# ------------------------------------------------------------------ ANALYSE
def analyser(ventes, promos, produits, cal, notes, stats, horizon_futur=13, horizon_test=26,
             top=None, seuils=None, progression=None) -> dict:
    """Lance toute l'analyse et renvoie les résultats sous forme de DataFrames."""
    s = {**SEUILS_DEFAUT, **(seuils or {})}
    notes = list(notes)

    if top:
        gros = ventes.groupby("code_produit").ventes.sum().nlargest(int(top)).index
        if ventes.code_produit.nunique() > top:
            notes.append(f"Analyse limitée aux {top} produits les plus vendus "
                         f"(sur {ventes.code_produit.nunique()}).")
        ventes = ventes[ventes.code_produit.isin(gros)]
        produits = produits[produits.code_produit.isin(gros)]

    ventes, qualite = nettoyer(ventes, stats)
    origine = ventes.semaine.min()
    lancements = produits.set_index("code_produit").date_lancement.to_dict()
    libelles = produits.set_index("code_produit").libelle.to_dict()

    semaines = np.sort(ventes.semaine.unique())
    n = len(semaines)
    if n < MIN_SEMAINES:
        raise ErreurDonnees(f"Seulement {n} semaine(s) d'historique : il en faut au moins {MIN_SEMAINES}.")
    horizon_test = int(min(horizon_test, max(4, n // 4)))
    coupure = pd.Timestamp(semaines[-horizon_test - 1])
    futur = pd.date_range(pd.Timestamp(semaines[-1]) + pd.Timedelta(weeks=1),
                          periods=horizon_futur, freq="W-MON")
    if cal.semaine.max() < futur.max():
        ext = pd.date_range(cal.semaine.max() + pd.Timedelta(weeks=1), futur.max(), freq="W-MON")
        cal = pd.concat([cal, pd.DataFrame({"semaine": ext, "part_ramadan": part_ramadan(ext)})])

    backtest, prev_futur, trop_courts = [], [], []
    groupes = list(ventes.groupby("code_produit"))
    for i, (code, g) in enumerate(groupes):
        if progression:
            progression(i, len(groupes), code)
        g = g.set_index("semaine")
        lanc = lancements.get(code) if isinstance(lancements.get(code), str) else None
        train, test = g[g.index <= coupure], g[g.index > coupure]
        if len(train) >= 8 and len(test):
            p = prevoir(train.demande, test.index, code, promos, cal, lanc, origine)
            X = variables_explicatives(test.index, code, promos, cal, lanc, origine)
            for m in MODELES:
                backtest.append(pd.DataFrame({
                    "semaine": test.index, "code_produit": code, "modele": m,
                    "reel": test.ventes.to_numpy(), "prevu": p[m],
                    "rupture": test.rupture.to_numpy(), "remise": X.remise.to_numpy(),
                    "post_promo": X.post_promo.to_numpy(), "ramadan": X.ramadan.to_numpy()}))
        else:
            trop_courts.append(code)
        pf = prevoir(g.demande, futur, code, promos, cal, lanc, origine)
        for m in MODELES:
            prev_futur.append(pd.DataFrame({"semaine": futur, "code_produit": code,
                                            "modele": m, "prevu": pf[m]}))
    if progression:
        progression(len(groupes), len(groupes), "")
    if trop_courts:
        notes.append(f"{len(trop_courts)} produit(s) trop récents pour le backtest "
                     f"(prévus quand même) : {', '.join(trop_courts[:10])}")
    if not backtest:
        raise ErreurDonnees("Aucun produit n'a assez d'historique pour le backtest (8 semaines minimum).")

    bt = pd.concat(backtest, ignore_index=True)
    bt["ecart"] = bt.prevu - bt.reel
    bt["ecart_pct"] = (bt.ecart / bt.reel.where(bt.reel > 0)).round(4)
    bt["mois"] = bt.semaine.dt.to_period("M").astype(str)

    kpi_modele = kpi(bt, ["modele"]).sort_values("forecast_accuracy", ascending=False)
    kpi_produit = kpi(bt, ["code_produit", "modele"])
    kpi_mois = kpi(bt, ["mois", "modele"])
    meilleur_global = kpi_modele.modele.iloc[0]
    meilleur = (kpi_produit.dropna(subset=["forecast_accuracy"])
                .sort_values("forecast_accuracy", ascending=False)
                .groupby("code_produit").head(1).set_index("code_produit").modele)
    meilleur = meilleur.reindex(ventes.code_produit.unique()).fillna(meilleur_global)
    meilleur.index.name = "code_produit"

    # Écarts significatifs (meilleur modèle de chaque produit)
    sel = bt[bt.modele == bt.code_produit.map(meilleur)].copy()
    lanc_ts = pd.to_datetime(sel.code_produit.map(lancements))
    sel["age_semaines"] = ((sel.semaine - lanc_ts).dt.days / 7).fillna(999)
    ecarts = sel[sel.ecart_pct.abs() > s["ecart"]].copy()
    ecarts["cause_probable"] = (ecarts.apply(cause_probable, axis=1) if len(ecarts)
                                else pd.Series(dtype=str))
    ecarts["libelle"] = ecarts.code_produit.map(libelles)
    ecarts = ecarts.drop(columns=["age_semaines"])
    causes = (ecarts.groupby("cause_probable")
              .agg(nb_semaines=("ecart", "size"), ecart_abs_total=("ecart", lambda e: e.abs().sum()))
              .sort_values("ecart_abs_total", ascending=False).reset_index())

    # Synthèse : KPI du modèle retenu pour chaque produit
    synthese = kpi_produit[kpi_produit.modele == kpi_produit.code_produit.map(meilleur)].copy()
    synthese["libelle"] = synthese.code_produit.map(libelles)

    # Alertes
    alertes = []
    for _, r in synthese.iterrows():
        c = r.code_produit
        if pd.isna(r.forecast_accuracy):
            continue
        if r.forecast_bias > s["biais"]:
            alertes.append((c, "Risque", "Surprévision : risque de surstock", f"Bias {r.forecast_bias:+.1%}"))
        if r.forecast_bias < -s["biais"]:
            alertes.append((c, "Risque", "Sous-prévision : risque de rupture", f"Bias {r.forecast_bias:+.1%}"))
        if r.forecast_accuracy < s["accuracy"]:
            alertes.append((c, "Risque", "Prévision peu fiable, à revoir en Demand Review",
                            f"Accuracy {r.forecast_accuracy:.1%}"))

    pf_tous = pd.concat(prev_futur, ignore_index=True)
    pf_best = pf_tous[pf_tous.modele == pf_tous.code_produit.map(meilleur)].copy()
    hist = ventes.set_index(["code_produit", "semaine"]).ventes
    for c, g in pf_best.groupby("code_produit"):
        an_dernier = [hist.get((c, w - pd.Timedelta(weeks=52)), np.nan) for w in g.semaine]
        base = np.nansum(an_dernier)
        if base > 0 and not np.isnan(an_dernier).any():
            var = g.prevu.sum() / base - 1
            if var > s["variation"]:
                alertes.append((c, "Opportunité", f"Hausse attendue sur {horizon_futur} semaines : "
                                "sécuriser l'approvisionnement", f"{var:+.1%} vs même période N-1"))
            elif var < -s["variation"]:
                alertes.append((c, "Risque", f"Baisse attendue sur {horizon_futur} semaines : ajuster les achats",
                                f"{var:+.1%} vs même période N-1"))
        nb_promo = int((variables_explicatives(g.semaine, c, promos, cal, None, origine).remise > 0).sum())
        if nb_promo:
            alertes.append((c, "Opportunité", "Promotion planifiée sur l'horizon : à valider avec Sales/Marketing",
                            f"{nb_promo} semaine(s) de promo"))
    ram_futur = cal[(cal.semaine.isin(futur)) & (cal.part_ramadan > 0)]
    if len(ram_futur):
        alertes.append(("TOUS", "Opportunité", "Ramadan dans l'horizon : vérifier l'effet attendu par produit",
                        f"à partir de la semaine du {ram_futur.semaine.min():%d/%m/%Y}"))
    alertes = pd.DataFrame(alertes, columns=["code_produit", "type", "message", "detail"])
    alertes["libelle"] = alertes.code_produit.map(libelles).fillna("Tous les produits")

    pf_best["libelle"] = pf_best.code_produit.map(libelles)
    pf_tous["libelle"] = pf_tous.code_produit.map(libelles)
    sel_best = bt[bt.modele == bt.code_produit.map(meilleur)]

    return {
        "qualite": qualite, "notes": notes, "backtest": bt, "kpi_modele": kpi_modele,
        "kpi_produit": kpi_produit, "kpi_mois": kpi_mois, "synthese": synthese,
        "meilleur": meilleur, "ecarts": ecarts, "causes": causes, "alertes": alertes,
        "prevision": pf_best, "prevision_tous": pf_tous, "historique": ventes,
        "produits": produits, "coupure": coupure, "horizon_test": horizon_test,
        "horizon_futur": horizon_futur, "seuils": s,
        "accuracy_globale": accuracy(sel_best.reel, sel_best.prevu),
        "bias_global": biais(sel_best.reel, sel_best.prevu),
    }


def tables_export(r: dict) -> dict:
    """Tables à exporter (Excel / CSV / Power BI)."""
    return {
        "qualite_donnees": r["qualite"], "backtest": r["backtest"], "kpi_par_modele": r["kpi_modele"],
        "kpi_par_produit": r["kpi_produit"], "kpi_par_mois": r["kpi_mois"],
        "ecarts_significatifs": r["ecarts"], "causes_ecarts": r["causes"], "alertes": r["alertes"],
        f"prevision_{r['horizon_futur']}_semaines": r["prevision"], "produits": r["produits"],
        "historique": r["historique"],
    }
