"""
PRÉVISION++ — Version ligne de commande (l'application avec interface est app.py).

Usage :
  py src/pipeline.py                                  # données de démonstration
  py src/pipeline.py --modele                         # crée modele_mes_donnees.xlsx à remplir
  py src/pipeline.py --fichier mes_donnees.xlsx       # VOS données
  options : --horizon 13  --test 26  --top 50  --sorties resultats
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chargement import ErreurDonnees, charger_fichier, creer_modele  # noqa: E402
from moteur import MODELES, RACINE, analyser, charger_demo, tables_export  # noqa: E402


def executer(fichier=None, sorties=None, horizon_futur=13, horizon_test=26, top=None):
    if fichier:
        donnees = charger_fichier(Path(fichier))
        sorties = Path(sorties or RACINE / "resultats")
    else:
        donnees = charger_demo()
        sorties = Path(sorties or RACINE / "outputs")
    sorties.mkdir(parents=True, exist_ok=True)

    ventes = donnees[0]
    print(f"{ventes.code_produit.nunique()} produits, {ventes.semaine.nunique()} semaines. Calcul en cours...")
    r = analyser(*donnees, horizon_futur=horizon_futur, horizon_test=horizon_test, top=top)

    with pd.ExcelWriter(sorties / "prevision_plus_plus.xlsx") as xl:
        for nom, df in tables_export(r).items():
            df.to_csv(sorties / f"{nom}.csv", index=False)
            df.to_excel(xl, sheet_name=nom[:31], index=False)
    graphiques(r["backtest"], r["kpi_modele"], r["historique"], r["prevision"], r["causes"],
               r["coupure"], sorties, r["horizon_test"], r["horizon_futur"])

    if r["notes"]:
        print("\n=== Remarques sur vos données ===")
        for x in r["notes"]:
            print(" -", x)
    print("\n=== Qualité des données ===")
    print(r["qualite"].to_string(index=False))
    print(f"\n=== KPI par modèle (backtest {r['horizon_test']} semaines) ===")
    print(r["kpi_modele"].assign(forecast_accuracy=lambda d: d.forecast_accuracy.map("{:.1%}".format),
                                 forecast_bias=lambda d: d.forecast_bias.map("{:+.1%}".format))
          [["modele", "forecast_accuracy", "forecast_bias"]].to_string(index=False))
    print("\n=== Meilleur modèle par produit ===")
    print(r["meilleur"].value_counts().to_string())
    print("\n=== Causes des écarts significatifs ===")
    print(r["causes"].to_string(index=False) if len(r["causes"]) else "Aucun écart > 25 %.")
    a = r["alertes"]
    print(f"\n=== {len(a)} alertes ===")
    print(a[["code_produit", "type", "message", "detail"]].to_string(index=False) if len(a) else "Aucune.")
    print(f"\nRésultats enregistrés dans : {sorties}")


def graphiques(bt, kpi_modele, ventes, pf_best, causes, coupure, sorties, horizon_test, horizon_futur):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    couleurs = {"Naïf saisonnier": "#9ca3af", "Holt-Winters": "#3b6ea5", "Régression": "#f97316"}

    # KPI par modèle
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    k = kpi_modele.set_index("modele").reindex(MODELES)
    ax[0].bar(k.index, k.forecast_accuracy * 100, color=[couleurs[m] for m in k.index])
    ax[0].set_title("Forecast Accuracy (%)"); ax[0].set_ylim(0, 100)
    for i, v in enumerate(k.forecast_accuracy * 100):
        ax[0].text(i, v + 1.5, f"{v:.1f}", ha="center")
    ax[1].bar(k.index, k.forecast_bias * 100, color=[couleurs[m] for m in k.index])
    ax[1].axhline(0, color="black", lw=.8); ax[1].set_title("Forecast Bias (%)")
    lim = max(5, np.nanmax(np.abs(k.forecast_bias)) * 100 * 1.6)
    ax[1].set_ylim(-lim, lim)
    for i, v in enumerate(k.forecast_bias * 100):
        ax[1].text(i, v + (lim * .06 if v >= 0 else -lim * .12), f"{v:+.1f}", ha="center")
    fig.suptitle(f"Backtest sur {horizon_test} semaines, {bt.code_produit.nunique()} produits",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(sorties / "kpi_modeles.png"); plt.close(fig)

    # Prévu vs réel pour les 2 produits les plus vendus
    tops = ventes.groupby("code_produit").ventes.sum().nlargest(2).index.tolist()
    fig, axes = plt.subplots(len(tops), 1, figsize=(11, 3.3 * len(tops)), sharex=True, squeeze=False)
    for ax, code in zip(axes[:, 0], tops):
        h = ventes[(ventes.code_produit == code) & (ventes.semaine > coupure - pd.Timedelta(weeks=78))]
        ax.plot(h.semaine, h.ventes, color="black", lw=1.4, label="Réel")
        for m in MODELES:
            d = bt[(bt.code_produit == code) & (bt.modele == m)]
            ax.plot(d.semaine, d.prevu, color=couleurs[m], lw=1.4, label=m)
        f = pf_best[pf_best.code_produit == code]
        ax.plot(f.semaine, f.prevu, color="#16a34a", lw=1.8, ls="--", label=f"Prévision {horizon_futur} sem.")
        ax.axvline(coupure, color="#6b7280", ls=":", lw=1)
        titre = code if str(f.libelle.iloc[0]) == code else f"{code} · {f.libelle.iloc[0]}"
        ax.set_title(titre, loc="left", fontweight="bold")
    axes[0, 0].legend(ncol=5, fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(sorties / "prevu_vs_reel.png"); plt.close(fig)

    # Causes des écarts
    if len(causes):
        fig, ax = plt.subplots(figsize=(8, 3.4))
        c = causes.sort_values("ecart_abs_total")
        ax.barh(c.cause_probable, c.ecart_abs_total, color="#3b6ea5")
        ax.set_title("Écarts > 25 % : volume d'écart par cause probable", loc="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(sorties / "causes_ecarts.png"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="PRÉVISION++ : prévision de la demande")
    ap.add_argument("--fichier", help="vos données (Excel ou CSV : date, produit, quantite)")
    ap.add_argument("--modele", action="store_true", help="crée modele_mes_donnees.xlsx à remplir")
    ap.add_argument("--sorties", help="dossier des résultats (défaut : resultats/ ou outputs/)")
    ap.add_argument("--horizon", type=int, default=13, help="semaines à prévoir (défaut 13)")
    ap.add_argument("--test", type=int, default=26, help="semaines de backtest (défaut 26)")
    ap.add_argument("--top", type=int, help="ne garder que les N produits les plus vendus")
    a = ap.parse_args()
    if a.modele:
        chemin = RACINE / "modele_mes_donnees.xlsx"
        creer_modele(chemin)
        print(f"Modèle créé : {chemin}\nRemplissez-le, puis : py src\\pipeline.py --fichier {chemin.name}")
        return
    try:
        executer(a.fichier, a.sorties, a.horizon, a.test, a.top)
    except ErreurDonnees as e:
        sys.exit(f"\n[ERREUR] {e}\n")


if __name__ == "__main__":
    main()
