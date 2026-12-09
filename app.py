"""
PRÉVISION++ — Application de prévision de la demande (interface web locale).

Lancement :  double-clic sur « Lancer PREVISION++.bat »
        ou :  py -m streamlit run app.py
"""
import io
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))
import base  # noqa: E402
from chargement import ErreurDonnees, charger_fichier, creer_modele  # noqa: E402
from moteur import MODELES, SEUILS_DEFAUT, analyser, charger_demo, tables_export  # noqa: E402

VERSION = "1.0"
BLEU_NUIT, ORANGE, VERT, ROUGE, GRIS = "#0f3d5e", "#f97316", "#16a34a", "#dc2626", "#9ca3af"
COULEURS = {"Réel": "#111827", "Naïf saisonnier": GRIS, "Holt-Winters": "#3b6ea5",
            "Régression": ORANGE, "Prévision future": VERT}
LIBELLES_QUALITE = {
    "lignes_brutes": "Lignes lues", "doublons": "Doublons supprimés",
    "valeurs_manquantes": "Valeurs manquantes (interpolées)",
    "valeurs_negatives": "Valeurs négatives (corrigées)",
    "semaines_en_rupture": "Semaines en rupture (demande reconstituée)",
    "produits": "Produits", "semaines_historique": "Semaines d'historique",
    "premiere_semaine": "Première semaine", "derniere_semaine": "Dernière semaine",
}

st.set_page_config(page_title="PRÉVISION++", page_icon="📈", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 2rem; max-width: 1400px;}}
  .entete {{border-bottom: 3px solid {ORANGE}; padding-bottom: .4rem; margin-bottom: 1rem;}}
  .entete h1 {{color: {BLEU_NUIT}; margin: 0; font-size: 2rem;}}
  .entete p {{color: #4b5563; margin: 0;}}
  .carte {{background: #f4f6f9; border-radius: 10px; padding: 1rem 1.2rem; height: 100%;}}
  .carte h4 {{color: {BLEU_NUIT}; margin: 0 0 .3rem 0;}}
  div[data-testid="stMetric"] {{background: #f4f6f9; border-radius: 10px; padding: .7rem 1rem;}}
  section[data-testid="stSidebar"] h2 {{color: {BLEU_NUIT};}}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------- utilitaires
@st.cache_data(show_spinner=False)
def lire_fichier(octets: bytes, nom: str):
    return charger_fichier(io.BytesIO(octets), nom)


@st.cache_data(show_spinner=False)
def lire_demo():
    return charger_demo()


@st.cache_data(show_spinner=False)
def modele_excel() -> bytes:
    buf = io.BytesIO()
    creer_modele(buf)
    return buf.getvalue()


def excel(tables: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xl:
        for nom, df in tables.items():
            df.to_excel(xl, sheet_name=nom[:31], index=False)
    return buf.getvalue()


def pct(x, signe=False) -> str:
    if pd.isna(x):
        return "–"
    return f"{x:+.1%}".replace(".", ",") if signe else f"{x:.1%}".replace(".", ",")


def nb(x) -> str:
    return f"{x:,.0f}".replace(",", " ")


def echelle_couleurs(series):
    dom = [s for s in COULEURS if s in series]
    return alt.Scale(domain=dom, range=[COULEURS[s] for s in dom])


LOCALE_FR = {
    "number": {"decimal": ",", "thousands": "\u202f", "grouping": [3], "currency": ["", " DA"]},
    "time": {"dateTime": "%A %e %B %Y à %X", "date": "%d/%m/%Y", "time": "%H:%M:%S", "periods": ["AM", "PM"],
             "days": ["dimanche", "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi"],
             "shortDays": ["dim.", "lun.", "mar.", "mer.", "jeu.", "ven.", "sam."],
             "months": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
                        "septembre", "octobre", "novembre", "décembre"],
             "shortMonths": ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août",
                             "sept.", "oct.", "nov.", "déc."]},
}


def graphe(chart, cible=st):
    """Affiche un graphique Altair en français."""
    cible.altair_chart(chart.configure(locale=LOCALE_FR).configure_axis(labelLimit=260),
                       width="stretch")


def entete(titre, sous_titre):
    st.markdown(f'<div class="entete"><h1>{titre}</h1><p>{sous_titre}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## PRÉVISION++")
    st.caption("Prévision de la demande et Demand Review (S&OP)")

    st.markdown("#### 1. Données")
    source = st.radio("Source", ["Mon fichier", "Données de démonstration"], label_visibility="collapsed")
    donnees, nom_source, erreur = None, None, None
    if source == "Mon fichier":
        fichier = st.file_uploader("Fichier de ventes (Excel ou CSV)", type=["xlsx", "xls", "csv"],
                                   help="Colonnes minimum : date, produit, quantité. "
                                        "Feuilles facultatives : produits, promotions, ruptures.")
        st.download_button("Télécharger le modèle Excel", modele_excel(), "modele_mes_donnees.xlsx",
                           width="stretch")
        if fichier is not None:
            nom_source = fichier.name
            try:
                donnees = lire_fichier(fichier.getvalue(), fichier.name)
            except ErreurDonnees as e:
                erreur = str(e)
    else:
        nom_source = "Démonstration (boissons, 10 produits)"
        donnees = lire_demo()

    st.markdown("#### 2. Paramètres")
    horizon = st.slider("Semaines à prévoir", 4, 26, 13)
    test = st.slider("Semaines de test (backtest)", 4, 52, 26,
                     help="Les modèles sont testés sur ces dernières semaines, sans les avoir vues.")
    top = st.number_input("Limiter aux N produits les plus vendus (0 = tous)", 0, 5000, 0, step=10)
    with st.expander("Seuils d'alerte"):
        s_biais = st.number_input("Bias au-delà de (%)", 1, 50, int(SEUILS_DEFAUT["biais"] * 100))
        s_acc = st.number_input("Accuracy en dessous de (%)", 10, 99, int(SEUILS_DEFAUT["accuracy"] * 100))
        s_ecart = st.number_input("Écart significatif au-delà de (%)", 5, 100, int(SEUILS_DEFAUT["ecart"] * 100))

    lancer = st.button("Lancer la prévision", type="primary", width="stretch", disabled=donnees is None)
    st.divider()
    st.caption(f"PRÉVISION++ v{VERSION} · [Tarek Abdelaziz LEDRA](https://github.com/tarek1921)")


# ------------------------------------------------------------------- calcul
if lancer and donnees is not None:
    barre = st.progress(0.0, text="Préparation des données...")

    def suivre(i, n, code):
        barre.progress(min(i / max(n, 1), 1.0), text=f"Prévision des produits : {i}/{n} {code}")

    try:
        r = analyser(*donnees, horizon_futur=horizon, horizon_test=test, top=top or None,
                     seuils={"biais": s_biais / 100, "accuracy": s_acc / 100, "ecart": s_ecart / 100},
                     progression=suivre)
        st.session_state.update(r=r, source=nom_source, analyse_id=base.enregistrer_analyse(r, nom_source),
                                consensus_valide=False)
        st.session_state.pop("editeur_consensus", None)
        barre.empty()
    except ErreurDonnees as e:
        barre.empty()
        erreur = str(e)

if erreur:
    st.error(f"**Problème dans les données :** {erreur}")


# --------------------------------------------------------------- accueil
def page_accueil():
    entete("PRÉVISION++", "Prévoir la demande, mesurer la justesse des prévisions, préparer la Demand Review.")
    c1, c2, c3 = st.columns(3)
    etapes = [
        ("1. Importez vos ventes", "Un fichier Excel ou CSV : date, produit, quantité. "
         "Par jour ou par semaine, d'une caisse, d'un ERP ou tenu à la main."),
        ("2. Lancez la prévision", "Trois modèles sont testés sur vos dernières semaines. "
         "Le plus juste est retenu pour chaque produit."),
        ("3. Analysez et validez", "Accuracy, bias, écarts et alertes. Ajustez la prévision "
         "avec l'avis commercial, puis validez le consensus."),
    ]
    for col, (t, d) in zip((c1, c2, c3), etapes):
        col.markdown(f'<div class="carte"><h4>{t}</h4>{d}</div>', unsafe_allow_html=True)
    st.write("")

    if donnees is not None:
        ventes, _, produits, _, notes, _ = donnees
        st.subheader(f"Données chargées : {nom_source}")
        m = st.columns(3)
        m[0].metric("Produits", ventes.code_produit.nunique())
        m[1].metric("Semaines", ventes.semaine.nunique())
        m[2].metric("Période", f"{ventes.semaine.min():%m/%Y} → {ventes.semaine.max():%m/%Y}")
        for n_ in notes:
            st.info(n_)
        tot = ventes.groupby("semaine", as_index=False).ventes.sum()
        graphe(alt.Chart(tot).mark_area(color=BLEU_NUIT, opacity=.15, line={"color": BLEU_NUIT})
                        .encode(x=alt.X("semaine:T", title=None), y=alt.Y("ventes:Q", title="Ventes totales / semaine"),
                                tooltip=[alt.Tooltip("semaine:T", format="%d/%m/%Y"), alt.Tooltip("ventes:Q", format=",.0f")])
                        .properties(height=260))
        st.success("Les données sont prêtes. Cliquez sur **Lancer la prévision** dans le menu de gauche.")
    else:
        st.subheader("Format attendu")
        st.dataframe(pd.DataFrame({"date": ["06/01/2025", "06/01/2025", "07/01/2025"],
                                   "produit": ["P001", "P002", "P001"], "quantite": [120, 40, 95]}),
                     hide_index=True)
        st.caption("Les noms de colonnes courants sont reconnus (Date, Jour, Article, Code, SKU, Qté, Ventes…). "
                   "Pour tester sans fichier, choisissez **Données de démonstration** à gauche.")
    page_historique(compacte=True)


# ------------------------------------------------------- vue d'ensemble
def page_ensemble(r):
    risques = int((r["alertes"].type == "Risque").sum())
    m = st.columns(4)
    m[0].metric("Forecast Accuracy", pct(r["accuracy_globale"]),
                help="1 − Σ|prévu − réel| / Σ réel, sur la période de test, avec le modèle retenu par produit.")
    m[1].metric("Forecast Bias", pct(r["bias_global"], signe=True),
                help="Σ(prévu − réel) / Σ réel. Positif : surprévision (surstock). Négatif : sous-prévision (rupture).")
    m[2].metric("Produits analysés", r["historique"].code_produit.nunique())
    m[3].metric("Alertes de risque", risques)
    for n_ in r["notes"]:
        st.info(n_)

    g, d = st.columns(2)
    k = r["kpi_modele"].copy()
    k["label"] = k.forecast_accuracy.map(pct)
    barres = alt.Chart(k).encode(
        x=alt.X("modele:N", sort=list(k.modele), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("forecast_accuracy:Q", title="Forecast Accuracy", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("modele:N", scale=echelle_couleurs(MODELES), legend=None),
        tooltip=["modele", alt.Tooltip("forecast_accuracy:Q", format=".1%"),
                 alt.Tooltip("forecast_bias:Q", format="+.1%", title="bias")])
    g.markdown(f"**Comparaison des modèles** (test sur {r['horizon_test']} semaines)")
    graphe((barres.mark_bar(size=60) + barres.mark_text(dy=-9, fontWeight="bold").encode(text="label"))
           .properties(height=300), g)

    km = r["kpi_mois"].assign(mois=lambda x: pd.to_datetime(x.mois))
    d.markdown("**Accuracy par mois**")
    graphe(alt.Chart(km).mark_line(point=True).encode(
        x=alt.X("yearmonth(mois):T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0)),
        y=alt.Y("forecast_accuracy:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        color=alt.Color("modele:N", scale=echelle_couleurs(MODELES), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("yearmonth(mois):T", format="%B %Y", title="mois"), "modele",
                 alt.Tooltip("forecast_accuracy:Q", format=".1%")]).properties(height=300), d)

    st.markdown("**Synthèse par produit** (les moins fiables en premier)")
    syn = r["synthese"].sort_values("forecast_accuracy")
    st.dataframe(
        syn[["code_produit", "libelle", "modele", "forecast_accuracy", "forecast_bias", "reel", "prevu"]]
        .assign(forecast_bias=lambda x: x.forecast_bias * 100),
        hide_index=True, width="stretch",
        column_config={
            "code_produit": "Code", "libelle": "Produit", "modele": "Modèle retenu",
            "forecast_accuracy": st.column_config.ProgressColumn("Accuracy", format="percent", min_value=0, max_value=1),
            "forecast_bias": st.column_config.NumberColumn("Bias (%)", format="%+.1f"),
            "reel": st.column_config.NumberColumn("Réel (test)", format="localized"),
            "prevu": st.column_config.NumberColumn("Prévu (test)", format="localized")})


# --------------------------------------------------------- prévu vs réel
def page_produit(r):
    vol = r["historique"].groupby("code_produit").ventes.sum().sort_values(ascending=False)
    lib = r["produits"].set_index("code_produit").libelle.to_dict()
    choix = {(c if str(lib.get(c, c)) == c else f"{c} · {lib.get(c)}"): c for c in vol.index}
    c1, c2 = st.columns([2, 3])
    code = choix[c1.selectbox("Produit", list(choix))]
    modeles = c2.multiselect("Modèles affichés", MODELES, default=MODELES)

    coupure = r["coupure"]
    h = r["historique"]
    h = h[(h.code_produit == code) & (h.semaine > coupure - pd.Timedelta(weeks=78))]
    bt = r["backtest"][(r["backtest"].code_produit == code) & (r["backtest"].modele.isin(modeles))]
    fut = r["prevision"][r["prevision"].code_produit == code]
    data = pd.concat([
        pd.DataFrame({"semaine": h.semaine, "valeur": h.ventes, "serie": "Réel"}),
        pd.DataFrame({"semaine": bt.semaine, "valeur": bt.prevu, "serie": bt.modele}),
        pd.DataFrame({"semaine": fut.semaine, "valeur": fut.prevu, "serie": "Prévision future"}),
    ])
    lignes = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("semaine:T", title=None), y=alt.Y("valeur:Q", title="Quantité / semaine"),
        color=alt.Color("serie:N", scale=echelle_couleurs(data.serie.unique()),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.condition(alt.datum.serie == "Prévision future", alt.value([6, 4]), alt.value([1, 0])),
        tooltip=[alt.Tooltip("semaine:T", format="%d/%m/%Y"), "serie", alt.Tooltip("valeur:Q", format=",.0f")])
    regle = alt.Chart(pd.DataFrame({"x": [coupure]})).mark_rule(color="#6b7280", strokeDash=[3, 3]).encode(x="x:T")
    texte = alt.Chart(pd.DataFrame({"x": [coupure], "t": ["début du test"]})).mark_text(
        align="left", baseline="top", dx=5, color="#6b7280").encode(x="x:T", y=alt.value(4), text="t")
    graphe((lignes + regle + texte).properties(height=380))

    g, d = st.columns([2, 3])
    kp = r["kpi_produit"][r["kpi_produit"].code_produit == code]
    g.markdown("**Justesse des modèles pour ce produit**")
    g.dataframe(kp[["modele", "forecast_accuracy", "forecast_bias"]].assign(forecast_bias=lambda x: x.forecast_bias * 100)
                .sort_values("forecast_accuracy", ascending=False), hide_index=True, width="stretch",
                column_config={"modele": "Modèle",
                               "forecast_accuracy": st.column_config.ProgressColumn("Accuracy", format="percent",
                                                                                    min_value=0, max_value=1),
                               "forecast_bias": st.column_config.NumberColumn("Bias (%)", format="%+.1f")})
    d.markdown(f"**Prévision des {r['horizon_futur']} prochaines semaines** · modèle retenu : {r['meilleur'][code]}")
    d.dataframe(fut[["semaine", "prevu"]], hide_index=True, width="stretch",
                column_config={"semaine": st.column_config.DateColumn("Semaine du", format="DD/MM/YYYY"),
                               "prevu": st.column_config.NumberColumn("Prévision", format="localized")})


# ------------------------------------------------------------------ écarts
def page_ecarts(r):
    ec, causes = r["ecarts"], r["causes"]
    if ec.empty:
        st.success("Aucun écart significatif sur la période de test.")
        return
    st.markdown(f"**{len(ec)} semaines** où la prévision du modèle retenu s'écarte du réel de plus de "
                f"{r['seuils']['ecart']:.0%}, classées par cause probable.")
    graphe(alt.Chart(causes).mark_bar(color=BLEU_NUIT).encode(
        y=alt.Y("cause_probable:N", sort="-x", title=None),
        x=alt.X("ecart_abs_total:Q", title="Volume d'écart (unités)"),
        tooltip=["cause_probable", "nb_semaines", alt.Tooltip("ecart_abs_total:Q", format=",.0f")])
        .properties(height=40 * len(causes) + 40))
    filtre = st.multiselect("Filtrer par cause", list(causes.cause_probable), default=list(causes.cause_probable))
    vue = ec[ec.cause_probable.isin(filtre)].sort_values("ecart_pct", key=abs, ascending=False)
    st.dataframe(vue[["semaine", "code_produit", "libelle", "reel", "prevu", "ecart", "ecart_pct", "cause_probable"]]
                 .assign(ecart_pct=lambda x: x.ecart_pct * 100), hide_index=True, width="stretch",
                 column_config={"semaine": st.column_config.DateColumn("Semaine du", format="DD/MM/YYYY"),
                                "code_produit": "Code", "libelle": "Produit",
                                "reel": st.column_config.NumberColumn("Réel", format="localized"),
                                "prevu": st.column_config.NumberColumn("Prévu", format="localized"),
                                "ecart": st.column_config.NumberColumn("Écart", format="%+.0f"),
                                "ecart_pct": st.column_config.NumberColumn("Écart (%)", format="%+.0f"),
                                "cause_probable": "Cause probable"})


# ------------------------------------------------------------ demand review
def page_review(r):
    al = r["alertes"]
    c = st.columns(2)
    c[0].metric("Risques", int((al.type == "Risque").sum()))
    c[1].metric("Opportunités", int((al.type == "Opportunité").sum()))
    if len(al):
        types = st.segmented_control("Afficher", ["Risque", "Opportunité"], selection_mode="multi",
                                     default=["Risque", "Opportunité"])
        st.dataframe(al[al.type.isin(types or [])][["type", "code_produit", "libelle", "message", "detail"]],
                     hide_index=True, width="stretch",
                     column_config={"type": "Type", "code_produit": "Code", "libelle": "Produit",
                                    "message": st.column_config.TextColumn("Alerte", width="large"),
                                    "detail": "Détail"})

    st.subheader("Prévision consensus")
    st.caption("Ajustez la prévision statistique avec les informations des équipes Sales, Marketing et "
               "Supply Chain (promotion, client perdu, lancement...), puis validez. "
               "La prévision validée est enregistrée dans l'historique.")
    pv = r["prevision"]
    tot = (pv.groupby(["code_produit", "libelle", "modele"], as_index=False).prevu.sum()
           .rename(columns={"prevu": "prevision_statistique"}))
    tot["ajustement_pct"] = 0.0
    tot["commentaire"] = ""
    edite = st.data_editor(
        tot, key="editeur_consensus", hide_index=True, width="stretch",
        disabled=["code_produit", "libelle", "modele", "prevision_statistique"],
        column_config={"code_produit": "Code", "libelle": "Produit", "modele": "Modèle",
                       "prevision_statistique": st.column_config.NumberColumn(
                           f"Prévision stat. ({r['horizon_futur']} sem.)", format="localized"),
                       "ajustement_pct": st.column_config.NumberColumn("Ajustement (%)", min_value=-100.0,
                                                                       max_value=500.0, step=1.0, format="%+.0f"),
                       "commentaire": st.column_config.TextColumn("Commentaire / hypothèse", width="large")})
    edite["prevision_finale"] = (edite.prevision_statistique * (1 + edite.ajustement_pct / 100)).round()

    m = st.columns(3)
    stat, fin = edite.prevision_statistique.sum(), edite.prevision_finale.sum()
    m[0].metric("Prévision statistique", nb(stat))
    m[1].metric("Prévision consensus", nb(fin), delta=pct(fin / stat - 1, signe=True) if stat else None)
    m[2].metric("Produits ajustés", int((edite.ajustement_pct != 0).sum()))

    detail = pv.merge(edite[["code_produit", "ajustement_pct", "commentaire"]], on="code_produit")
    detail["prevision_statistique"] = detail.prevu
    detail["prevision_finale"] = (detail.prevu * (1 + detail.ajustement_pct / 100)).round()
    hebdo = detail.groupby("semaine", as_index=False)[["prevision_statistique", "prevision_finale"]].sum()
    hebdo = hebdo.melt("semaine", var_name="serie", value_name="valeur").replace(
        {"prevision_statistique": "Statistique", "prevision_finale": "Consensus"})
    graphe(alt.Chart(hebdo).mark_line(point=True).encode(
        x=alt.X("semaine:T", title=None), y=alt.Y("valeur:Q", title="Total / semaine"),
        color=alt.Color("serie:N", scale=alt.Scale(domain=["Statistique", "Consensus"], range=[GRIS, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("semaine:T", format="%d/%m/%Y"), "serie", alt.Tooltip("valeur:Q", format=",.0f")])
        .properties(height=260))

    consensus = detail[["semaine", "code_produit", "libelle", "modele", "prevision_statistique",
                        "ajustement_pct", "prevision_finale", "commentaire"]]
    b1, b2 = st.columns(2)
    if b1.button("Valider la prévision consensus", type="primary", width="stretch"):
        base.enregistrer_consensus(st.session_state["analyse_id"], consensus)
        st.session_state["consensus_valide"] = True
    if st.session_state.get("consensus_valide"):
        st.success(f"Prévision consensus validée et enregistrée (analyse n° {st.session_state['analyse_id']}).")
    b2.download_button("Télécharger la prévision consensus (Excel)",
                       excel({"prevision_consensus": consensus, "synthese_produits": edite}),
                       "prevision_consensus.xlsx", width="stretch")


# ----------------------------------------------------------------- qualité
def page_qualite(r):
    q = r["qualite"].copy()
    q["controle"] = q.controle.map(LIBELLES_QUALITE).fillna(q.controle)
    g, d = st.columns([2, 3])
    g.markdown("**Contrôles effectués**")
    g.dataframe(q, hide_index=True, width="stretch", column_config={"controle": "Contrôle", "valeur": "Résultat"})
    for n_ in r["notes"]:
        g.info(n_)
    vol = (r["historique"].groupby("code_produit", as_index=False).ventes.sum()
           .merge(r["produits"][["code_produit", "libelle"]], on="code_produit", how="left")
           .sort_values("ventes", ascending=False).head(25))
    d.markdown("**Volume total par produit** (25 premiers)")
    graphe(alt.Chart(vol).mark_bar(color=BLEU_NUIT).encode(
        y=alt.Y("libelle:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)), x=alt.X("ventes:Q", title="Quantité totale"),
        tooltip=["code_produit", "libelle", alt.Tooltip("ventes:Q", format=",.0f")])
        .properties(height=min(25, len(vol)) * 26 + 40), d)


# --------------------------------------------------------------- historique
def page_historique(compacte=False):
    h = base.liste_analyses()
    if compacte:
        if h.empty:
            return
        st.subheader("Dernières analyses")
        h = h.head(5)
    elif h.empty:
        st.info("Aucune analyse enregistrée pour le moment.")
        return
    vue = h.assign(accuracy=h.accuracy * 100, bias=h.bias * 100,
                   valide=h.valide.map({1: "Validée", 0: "Non validée"}))
    st.dataframe(vue[["id", "cree_le", "source", "produits", "semaines", "horizon", "accuracy", "bias",
                      "alertes_risque", "valide"]], hide_index=True, width="stretch",
                 column_config={"id": "N°", "cree_le": "Date", "source": "Données", "produits": "Produits",
                                "semaines": "Semaines", "horizon": "Horizon",
                                "accuracy": st.column_config.NumberColumn("Accuracy (%)", format="%.1f"),
                                "bias": st.column_config.NumberColumn("Bias (%)", format="%+.1f"),
                                "alertes_risque": "Risques", "valide": "Consensus"})
    if compacte:
        return
    validees = h[h.valide == 1]
    if validees.empty:
        st.caption("Validez une prévision dans l'onglet Demand Review pour la retrouver ici.")
    else:
        choix = st.selectbox("Consulter une prévision validée", validees.id,
                             format_func=lambda i: f"N° {i} · {validees.set_index('id').loc[i, 'cree_le']} · "
                                                   f"{validees.set_index('id').loc[i, 'source']}")
        pv = base.previsions_validees(int(choix))
        st.dataframe(pv.drop(columns=["analyse_id"]), hide_index=True, width="stretch")
        st.download_button("Télécharger (Excel)", excel({"prevision_validee": pv}),
                           f"prevision_validee_{choix}.xlsx")
    with st.expander("Supprimer une analyse"):
        a_suppr = st.selectbox("Analyse", h.id, key="suppr")
        if st.button("Supprimer définitivement"):
            base.supprimer_analyse(int(a_suppr))
            st.rerun()


# ------------------------------------------------------------------ exports
def page_exports(r):
    st.markdown("Toutes les tables de l'analyse dans un seul classeur, prêt pour **Excel** ou **Power BI** "
                "(Accueil > Obtenir des données > Classeur Excel).")
    st.download_button("Télécharger toutes les tables (Excel)", excel(tables_export(r)),
                       "prevision_plus_plus.xlsx", type="primary")
    st.download_button("Télécharger la prévision (CSV)",
                       r["prevision"].to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       f"prevision_{r['horizon_futur']}_semaines.csv")
    st.dataframe(pd.DataFrame([(k, len(v)) for k, v in tables_export(r).items()], columns=["Table", "Lignes"]),
                 hide_index=True)


# -------------------------------------------------------------------- pages
if "r" not in st.session_state:
    page_accueil()
else:
    r = st.session_state["r"]
    entete("PRÉVISION++", f"{st.session_state['source']} · {r['historique'].code_produit.nunique()} produits · "
           f"test sur {r['horizon_test']} semaines · prévision sur {r['horizon_futur']} semaines")
    onglets = st.tabs(["Vue d'ensemble", "Prévu vs réel", "Écarts", "Demand Review",
                       "Qualité des données", "Historique", "Exports"])
    with onglets[0]:
        page_ensemble(r)
    with onglets[1]:
        page_produit(r)
    with onglets[2]:
        page_ecarts(r)
    with onglets[3]:
        page_review(r)
    with onglets[4]:
        page_qualite(r)
    with onglets[5]:
        page_historique()
    with onglets[6]:
        page_exports(r)
