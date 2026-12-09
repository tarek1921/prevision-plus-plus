"""
PRÉVISION++ — Chargement de VOS données réelles.

Un seul fichier Excel (voir `modele_mes_donnees.xlsx`) :
  - feuille « ventes »      (obligatoire) : date, produit, quantite
        une ligne par vente, par jour ou par semaine. Le programme regroupe par semaine.
  - feuille « produits »    (facultatif)  : produit, libelle, date_lancement
  - feuille « promotions »  (facultatif)  : produit, date_debut, date_fin, remise (0,15 = 15 %)
  - feuille « ruptures »    (facultatif)  : produit, date
        semaines où le stock a manqué (les ventes y sont sous-estimées)

Un simple CSV (date, produit, quantite) est aussi accepté.
Les noms de colonnes sont reconnus en français ou en anglais (date/jour/semaine,
produit/article/sku/code, quantite/qte/ventes/quantity...).
"""
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# Dates approximatives du Ramadan (à un jour près selon l'observation)
RAMADAN = [
    ("2019-05-06", "2019-06-03"), ("2020-04-24", "2020-05-23"),
    ("2021-04-13", "2021-05-12"), ("2022-04-02", "2022-05-01"),
    ("2023-03-23", "2023-04-20"), ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19"),
    ("2027-02-08", "2027-03-09"), ("2028-01-28", "2028-02-26"),
    ("2029-01-16", "2029-02-14"), ("2030-01-06", "2030-02-04"),
]

class ErreurDonnees(Exception):
    """Problème dans les données fournies (message lisible par l'utilisateur)."""


SYNONYMES = {
    "date": ["date", "jour", "semaine", "date_vente", "week", "day", "periode"],
    "produit": ["produit", "code_produit", "article", "code_article", "sku", "code",
                "reference", "ref", "item", "product"],
    "quantite": ["quantite", "qte", "qty", "quantity", "ventes", "volume", "unites",
                 "sales", "nombre"],
    "libelle": ["libelle", "designation", "nom", "description", "name"],
    "date_lancement": ["date_lancement", "lancement", "launch", "launch_date"],
    "date_debut": ["date_debut", "debut", "start", "du"],
    "date_fin": ["date_fin", "fin", "end", "au"],
    "remise": ["remise", "reduction", "discount", "taux_remise", "promo"],
}


def _norme(txt) -> str:
    txt = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode()
    return txt.strip().lower().replace(" ", "_").replace("-", "_").replace("'", "")


def _colonnes(df: pd.DataFrame, voulues, feuille: str, facultatives=()) -> pd.DataFrame:
    """Renomme les colonnes reconnues ; erreur claire si une colonne obligatoire manque."""
    dispo = {_norme(c): c for c in df.columns}
    renom = {}
    for cible in list(voulues) + list(facultatives):
        trouve = next((dispo[s] for s in SYNONYMES[cible] if s in dispo), None)
        if trouve is not None:
            renom[trouve] = cible
        elif cible in voulues:
            raise ErreurDonnees(
                f"Feuille « {feuille} » : colonne « {cible} » introuvable. "
                f"Colonnes présentes : {', '.join(map(str, df.columns))}. "
                f"Noms acceptés : {', '.join(SYNONYMES[cible])}.")
    return df.rename(columns=renom)[[c for c in list(voulues) + list(facultatives)
                                     if c in renom.values()]]


def lundi(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d, dayfirst=True, errors="coerce").dt.normalize()
    return d - pd.to_timedelta(d.dt.weekday, unit="D")


def part_ramadan(semaines) -> np.ndarray:
    jours = set()
    for a, b in RAMADAN:
        jours.update(pd.date_range(a, b))
    return np.array([sum((s + pd.Timedelta(days=i)) in jours for i in range(7)) / 7
                     for s in semaines])


def charger_fichier(source, nom: str | None = None):
    """Lit un chemin ou un fichier envoyé (BytesIO + nom).
    Renvoie (ventes_hebdo, promos_hebdo, produits, calendrier, notes, stats)."""
    if isinstance(source, (str, Path)):
        source = Path(source)
        if not source.exists():
            raise ErreurDonnees(f"Fichier introuvable : {source}")
        nom = source.name
    nom = nom or "fichier.xlsx"
    notes = []

    try:
        if Path(nom).suffix.lower() in (".xlsx", ".xlsm", ".xls"):
            feuilles = {_norme(k): v for k, v in pd.read_excel(source, sheet_name=None).items()}
            if "ventes" not in feuilles:
                candidates = [k for k in feuilles if k not in ("lisez_moi", "produits", "promotions", "ruptures")]
                premiere = candidates[0] if candidates else next(iter(feuilles))
                notes.append(f"Pas de feuille « ventes » : la feuille « {premiere} » est utilisée.")
                feuilles["ventes"] = feuilles[premiere]
        else:
            feuilles = {"ventes": pd.read_csv(source, sep=None, engine="python", encoding_errors="replace")}
    except ErreurDonnees:
        raise
    except Exception as e:
        raise ErreurDonnees(f"Impossible de lire le fichier « {nom} » : {e}")

    # --- ventes -> semaines (lundi)
    v = _colonnes(feuilles["ventes"], ["date", "produit", "quantite"], "ventes")
    v["produit"] = v["produit"].astype(str).str.strip()
    v["quantite"] = pd.to_numeric(v["quantite"].astype(str).str.replace(",", ".").str.replace(" ", ""),
                                  errors="coerce")
    v["date"] = pd.to_datetime(v["date"], dayfirst=True, errors="coerce").dt.normalize()
    dates_ko = int(v["date"].isna().sum())
    if dates_ko:
        notes.append(f"{dates_ko} ligne(s) avec une date illisible ont été ignorées.")
    v = v.dropna(subset=["date"])
    v["semaine"] = v["date"] - pd.to_timedelta(v["date"].dt.weekday, unit="D")
    lignes_brutes = len(v)
    doublons = int(v.duplicated().sum())
    manquants = int(v.quantite.isna().sum())
    negatifs = int((v.quantite < 0).sum())
    v = v.drop_duplicates()
    v.loc[v.quantite < 0, "quantite"] = np.nan        # erreurs de saisie -> interpolées

    hebdo = (v.groupby(["produit", "semaine"], as_index=False)
              .agg(ventes=("quantite", lambda q: q.sum(min_count=1))))
    # Données quotidiennes : la dernière semaine est retirée si elle n'est pas finie
    quotidien = v["date"].dt.weekday.nunique() > 1
    derniere = hebdo.semaine.max()
    if quotidien and v["date"].max() < derniere + pd.Timedelta(days=6):
        hebdo = hebdo[hebdo.semaine < derniere]
        notes.append(f"Semaine du {derniere:%d/%m/%Y} incomplète : retirée de l'analyse.")

    # Semaines sans aucune vente (entre la 1re vente du produit et la fin) -> 0
    toutes = pd.date_range(hebdo.semaine.min(), hebdo.semaine.max(), freq="W-MON")
    complet, zeros = [], 0
    for p, g in hebdo.groupby("produit"):
        idx = toutes[toutes >= g.semaine.min()]
        s = g.set_index("semaine").ventes.reindex(idx)
        absentes = ~idx.isin(g.semaine)
        zeros += int(absentes.sum())
        s[absentes] = 0
        complet.append(pd.DataFrame({"semaine": idx, "code_produit": p, "ventes": s.to_numpy()}))
    if not complet:
        raise ErreurDonnees("Aucune vente exploitable dans le fichier (vérifiez les dates et les quantités).")
    ventes = pd.concat(complet, ignore_index=True)
    if zeros:
        notes.append(f"{zeros} semaine(s) sans aucune vente remplies par 0.")

    # --- ruptures
    ventes["rupture"] = 0
    if "ruptures" in feuilles:
        r = _colonnes(feuilles["ruptures"], ["produit", "date"], "ruptures")
        r["produit"] = r["produit"].astype(str).str.strip()
        r["semaine"] = lundi(r["date"])
        cle = set(zip(r.produit, r.semaine))
        ventes["rupture"] = [int((p, s) in cle) for p, s in zip(ventes.code_produit, ventes.semaine)]

    # --- produits
    codes = sorted(ventes.code_produit.unique())
    produits = pd.DataFrame({"code_produit": codes, "libelle": codes, "date_lancement": None})
    if "produits" in feuilles:
        p = _colonnes(feuilles["produits"], ["produit"], "produits",
                      facultatives=["libelle", "date_lancement"])
        p["produit"] = p["produit"].astype(str).str.strip()
        p = p.drop_duplicates("produit").set_index("produit")
        if "libelle" in p:
            produits["libelle"] = produits.code_produit.map(p.libelle).fillna(produits.libelle)
        if "date_lancement" in p:
            dl = pd.to_datetime(p.date_lancement, dayfirst=True, errors="coerce")
            produits["date_lancement"] = produits.code_produit.map(dl)
    # Lancement détecté automatiquement : 1re vente plus de 8 semaines après le début
    debut = ventes.semaine.min()
    premiere_vente = ventes[ventes.ventes > 0].groupby("code_produit").semaine.min()
    for i, r in produits.iterrows():
        if pd.isna(r.date_lancement) and premiere_vente.get(r.code_produit, debut) > debut + pd.Timedelta(weeks=8):
            produits.at[i, "date_lancement"] = premiere_vente[r.code_produit]
    produits["date_lancement"] = pd.to_datetime(produits.date_lancement).dt.strftime("%Y-%m-%d")
    produits["famille"] = ""

    # --- promotions -> une ligne par semaine
    promos = pd.DataFrame(columns=["semaine", "code_produit", "remise"])
    if "promotions" in feuilles:
        pr = _colonnes(feuilles["promotions"], ["produit", "date_debut", "date_fin", "remise"], "promotions")
        lignes = []
        for _, r in pr.iterrows():
            d0, d1 = lundi(pd.Series([r.date_debut]))[0], lundi(pd.Series([r.date_fin]))[0]
            remise = float(str(r.remise).replace("%", "").replace(",", "."))
            remise = remise / 100 if remise > 1 else remise
            if pd.isna(d0) or pd.isna(d1):
                continue
            for s in pd.date_range(d0, d1, freq="W-MON"):
                lignes.append((s, str(r.produit).strip(), remise))
        promos = (pd.DataFrame(lignes, columns=["semaine", "code_produit", "remise"])
                  .groupby(["semaine", "code_produit"], as_index=False).remise.max())

    # --- calendrier (historique + 1 an de futur)
    cal_sem = pd.date_range(ventes.semaine.min(), ventes.semaine.max() + pd.Timedelta(weeks=60), freq="W-MON")
    cal = pd.DataFrame({"semaine": cal_sem, "part_ramadan": part_ramadan(cal_sem).round(3)})

    stats = {"lignes_brutes": lignes_brutes, "doublons": doublons,
             "valeurs_manquantes": manquants, "valeurs_negatives": negatifs}
    return ventes, promos, produits, cal, notes, stats


def creer_modele(chemin: Path) -> None:
    """Crée un fichier Excel modèle à remplir avec ses propres données."""
    jours = pd.date_range("2025-01-06", periods=10, freq="D")
    ventes = pd.DataFrame({
        "date": list(jours.strftime("%d/%m/%Y")) * 2,
        "produit": ["P001"] * 10 + ["P002"] * 10,
        "quantite": [120, 95, 130, 110, 160, 210, 80, 115, 100, 140,
                     40, 35, 52, 47, 60, 75, 30, 44, 38, 50],
    })
    produits = pd.DataFrame({"produit": ["P001", "P002"],
                             "libelle": ["Produit exemple 1", "Produit exemple 2"],
                             "date_lancement": ["", ""]})
    promotions = pd.DataFrame({"produit": ["P001"], "date_debut": ["03/03/2025"],
                               "date_fin": ["16/03/2025"], "remise": [0.15]})
    ruptures = pd.DataFrame({"produit": ["P002"], "date": ["20/01/2025"]})
    lisez = pd.DataFrame({"Mode d'emploi": [
        "1. Remplacez les lignes d'exemple par vos données (gardez les noms de colonnes).",
        "2. Feuille ventes (obligatoire) : une ligne par vente, par jour ou par semaine.",
        "3. Feuilles produits, promotions, ruptures : facultatives, supprimez-les si vides.",
        "4. Remise : 0,15 ou 15 pour 15 %. Dates au format JJ/MM/AAAA.",
        "5. Il faut au moins 12 semaines d'historique ; 2 ans ou plus donnent les meilleurs résultats.",
        "6. Lancez : py src\\pipeline.py --fichier mes_donnees.xlsx",
    ]})
    with pd.ExcelWriter(chemin) as xl:
        lisez.to_excel(xl, sheet_name="LISEZ-MOI", index=False)
        ventes.to_excel(xl, sheet_name="ventes", index=False)
        produits.to_excel(xl, sheet_name="produits", index=False)
        promotions.to_excel(xl, sheet_name="promotions", index=False)
        ruptures.to_excel(xl, sheet_name="ruptures", index=False)
