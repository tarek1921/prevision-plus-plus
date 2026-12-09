"""
PRÉVISION++ — Historique des analyses et des prévisions validées (SQLite).

Tables :
  analyses   : une ligne par calcul lancé (fichier, KPI, date) ;
  previsions : prévision consensus validée en Demand Review
               (prévision statistique, ajustement, commentaire, prévision finale).
Garder les prévisions validées permet de mesurer plus tard leur justesse
face aux ventes réelles, comme dans un vrai processus S&OP.
"""
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

CHEMIN = Path(__file__).resolve().parents[1] / "prevision.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cree_le TEXT NOT NULL,
    source TEXT NOT NULL,
    produits INTEGER,
    semaines INTEGER,
    horizon INTEGER,
    accuracy REAL,
    bias REAL,
    alertes_risque INTEGER,
    valide INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS previsions (
    analyse_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    semaine TEXT NOT NULL,
    code_produit TEXT NOT NULL,
    libelle TEXT,
    modele TEXT,
    prevision_statistique REAL,
    ajustement_pct REAL,
    prevision_finale REAL,
    commentaire TEXT,
    PRIMARY KEY (analyse_id, semaine, code_produit)
);
"""


def connexion(chemin: Path = CHEMIN) -> sqlite3.Connection:
    con = sqlite3.connect(chemin)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def enregistrer_analyse(r: dict, source: str, chemin: Path = CHEMIN) -> int:
    with connexion(chemin) as con:
        cur = con.execute(
            "INSERT INTO analyses (cree_le, source, produits, semaines, horizon, accuracy, bias, alertes_risque)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), source,
             int(r["historique"].code_produit.nunique()), int(r["historique"].semaine.nunique()),
             int(r["horizon_futur"]), float(r["accuracy_globale"]), float(r["bias_global"]),
             int((r["alertes"].type == "Risque").sum())))
        return int(cur.lastrowid)


def enregistrer_consensus(analyse_id: int, consensus: pd.DataFrame, chemin: Path = CHEMIN) -> None:
    """consensus : semaine, code_produit, libelle, modele, prevision_statistique,
    ajustement_pct, prevision_finale, commentaire."""
    lignes = consensus.assign(semaine=consensus.semaine.dt.strftime("%Y-%m-%d"))
    with connexion(chemin) as con:
        con.execute("DELETE FROM previsions WHERE analyse_id = ?", (analyse_id,))
        con.executemany(
            "INSERT INTO previsions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(analyse_id, r.semaine, r.code_produit, r.libelle, r.modele, float(r.prevision_statistique),
              float(r.ajustement_pct), float(r.prevision_finale), r.commentaire or "")
             for r in lignes.itertuples()])
        con.execute("UPDATE analyses SET valide = 1 WHERE id = ?", (analyse_id,))


def liste_analyses(chemin: Path = CHEMIN) -> pd.DataFrame:
    with connexion(chemin) as con:
        return pd.read_sql("SELECT * FROM analyses ORDER BY id DESC", con)


def previsions_validees(analyse_id: int, chemin: Path = CHEMIN) -> pd.DataFrame:
    with connexion(chemin) as con:
        return pd.read_sql("SELECT * FROM previsions WHERE analyse_id = ? ORDER BY code_produit, semaine",
                           con, params=(analyse_id,))


def supprimer_analyse(analyse_id: int, chemin: Path = CHEMIN) -> None:
    with connexion(chemin) as con:
        con.execute("DELETE FROM analyses WHERE id = ?", (analyse_id,))
