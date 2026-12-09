"""
PRÉVISION++ — Génération d'un jeu de données de ventes hebdomadaires réaliste.

Contexte simulé : un distributeur de boissons en Algérie (10 références).
Les données sont SYNTHÉTIQUES (aucune donnée d'entreprise réelle) mais
reproduisent les phénomènes qu'un Demand Planner rencontre :
  - tendance de fond et saisonnalité estivale ;
  - effet Ramadan (dates mobiles, environ 11 jours plus tôt chaque année) ;
  - promotions (hausse des ventes puis creux post-promo) ;
  - lancement d'un nouveau produit (montée en charge) ;
  - ruptures de stock (ventes inférieures à la demande réelle) ;
  - défauts de qualité volontaires (doublons, valeurs manquantes, négatives).

Usage : python src/generer_donnees.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
GRAINE = 42

DEBUT = "2023-01-02"
FIN_HISTORIQUE = "2026-11-30"      # dernière semaine de ventes connue
FIN_CALENDRIER = "2027-03-01"      # le calendrier promo / Ramadan va plus loin (futur)

# Ramadan (dates approximatives, l'observation exacte peut varier d'un jour)
RAMADAN = [
    ("2023-03-23", "2023-04-20"),
    ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-29"),
    ("2026-02-18", "2026-03-19"),
    ("2027-02-08", "2027-03-09"),
]

# code, libellé, famille, volume de base/semaine, tendance annuelle,
# amplitude été, effet Ramadan, date de lancement
PRODUITS = [
    ("SKU01", "Soda Cola 1L",              "Soda",        5200,  0.03, 0.35,  0.20, None),
    ("SKU02", "Soda Orange 1L",            "Soda",        3100,  0.01, 0.40,  0.25, None),
    ("SKU03", "Eau minérale 1,5L",         "Eau",         9800,  0.05, 0.45,  0.10, None),
    ("SKU04", "Eau minérale 0,5L",         "Eau",         6400,  0.06, 0.55,  0.05, None),
    ("SKU05", "Jus Orange 1L",             "Jus",         2600,  0.02, 0.20,  0.55, None),
    ("SKU06", "Jus Pomme 1L",              "Jus",         1700, -0.04, 0.15,  0.45, None),
    ("SKU07", "Boisson énergétique 25cl",  "Énergétique", 1400,  0.12, 0.25, -0.30, None),
    ("SKU08", "Thé glacé 50cl",            "Thé",         1100,  0.08, 0.60,  0.00, None),
    ("SKU09", "Soda Citron 33cl canette",  "Soda",        2300, -0.02, 0.50,  0.15, None),
    ("SKU10", "Jus Mangue 1L (nouveau)",   "Jus",         1900,  0.00, 0.20,  0.50, "2025-09-01"),
]


def part_ramadan(semaines: pd.DatetimeIndex) -> np.ndarray:
    """Part (0 à 1) des 7 jours de chaque semaine qui tombent pendant le Ramadan."""
    jours_ramadan = set()
    for d, f in RAMADAN:
        jours_ramadan.update(pd.date_range(d, f))
    return np.array([
        sum((s + pd.Timedelta(days=i)) in jours_ramadan for i in range(7)) / 7
        for s in semaines
    ])


def calendrier_promos(rng, semaines, codes) -> pd.DataFrame:
    """Environ 6 promotions de 2 semaines par an et par produit, avec une remise de 10 à 25 %."""
    lignes = []
    n = len(semaines)
    for code in codes:
        i = rng.integers(2, 8)
        while i < n - 2:
            remise = float(rng.choice([0.10, 0.15, 0.20, 0.25]))
            for k in range(2):
                lignes.append((semaines[i + k], code, remise))
            i += int(rng.integers(6, 12))
    return pd.DataFrame(lignes, columns=["semaine", "code_produit", "remise"])


def main() -> None:
    rng = np.random.default_rng(GRAINE)
    DATA.mkdir(parents=True, exist_ok=True)

    cal = pd.date_range(DEBUT, FIN_CALENDRIER, freq="W-MON")
    ram = pd.Series(part_ramadan(cal), index=cal)
    promos = calendrier_promos(rng, cal, [p[0] for p in PRODUITS])

    hist = cal[cal <= FIN_HISTORIQUE]
    t_annees = np.arange(len(hist)) / 52
    sem_annee = hist.isocalendar().week.to_numpy().astype(float)
    saison = np.cos(2 * np.pi * (sem_annee - 29) / 52)   # pic mi-juillet

    lignes = []
    for code, lib, fam, base, tend, ete, eff_ram, lancement in PRODUITS:
        demande = base * (1 + tend) ** t_annees
        demande *= 1 + ete * saison
        demande *= 1 + eff_ram * ram.loc[hist].to_numpy()

        # promotions : élasticité aléatoire, puis creux la semaine qui suit
        p = promos[promos.code_produit == code].set_index("semaine")["remise"]
        remise = p.reindex(hist).fillna(0).to_numpy()
        elasticite = rng.uniform(2.0, 3.0)
        demande *= 1 + elasticite * remise
        apres = (np.roll(remise, 1) > 0) & (remise == 0)
        demande *= np.where(apres, 0.88, 1.0)

        # lancement : montée en charge progressive
        if lancement:
            age = (hist - pd.Timestamp(lancement)).days / 7
            demande *= np.where(age < 0, 0, 1 - np.exp(-(np.maximum(age, 0) + 1) / 6))

        demande *= rng.lognormal(0, 0.08, len(hist))      # bruit

        # ruptures de stock : environ 2 % des semaines, les ventes sont contraintes
        rupture = (rng.random(len(hist)) < 0.02) & (demande > 0)
        ventes = np.where(rupture, demande * rng.uniform(0.3, 0.7, len(hist)), demande)

        for s, v, r in zip(hist, ventes, rupture):
            if lancement and s < pd.Timestamp(lancement):
                continue
            lignes.append((s, code, round(float(v)), int(r)))

    ventes = pd.DataFrame(lignes, columns=["semaine", "code_produit", "ventes", "rupture"])

    # défauts de qualité volontaires (le pipeline doit les détecter et les corriger)
    idx = rng.choice(ventes.index, 7, replace=False)
    ventes.loc[idx[:5], "ventes"] = np.nan          # valeurs manquantes
    ventes.loc[idx[5:], "ventes"] *= -1             # valeurs négatives (erreurs de saisie)
    ventes = pd.concat([ventes, ventes.sample(3, random_state=GRAINE)])  # doublons
    ventes = ventes.sample(frac=1, random_state=GRAINE).reset_index(drop=True)

    produits = pd.DataFrame(
        [(c, l, f, d) for c, l, f, *_, d in PRODUITS],
        columns=["code_produit", "libelle", "famille", "date_lancement"],
    )
    calendrier = pd.DataFrame({"semaine": cal, "part_ramadan": ram.round(3).to_numpy()})

    ventes.to_csv(DATA / "ventes_hebdo.csv", index=False)
    promos.to_csv(DATA / "promotions.csv", index=False)
    produits.to_csv(DATA / "produits.csv", index=False)
    calendrier.to_csv(DATA / "calendrier.csv", index=False)
    print(f"{len(ventes)} lignes de ventes, {len(promos)} semaines de promo -> {DATA}")


if __name__ == "__main__":
    main()
