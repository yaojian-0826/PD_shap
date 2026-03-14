import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import shap
import io
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve,
                             classification_report)

warnings.filterwarnings('ignore')
matplotlib.use('Agg')

# ══════════════════════════════════════════
#  Page config
# ══════════════════════════════════════════
st.set_page_config(
    page_title="RF + SHAP Clinical Calculator",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════
#  Custom CSS
# ══════════════════════════════════════════
st.markdown("""
<style>
/* Header banner */
.hero {
    background: linear-gradient(135deg, #3730a3 0%, #4f46e5 60%, #818cf8 100%);
    color: white;
    padding: 2rem 2.5rem 1.6rem;
    border-radius: 16px;
    margin-bottom: 1.8rem;
    box-shadow: 0 4px 24px rgba(79,70,229,0.22);
}
.hero h1 { font-size: 1.85rem; font-weight: 800; margin: 0 0 0.3rem; letter-spacing: -0.5px; }
.hero p  { font-size: 0.95rem; margin: 0; opacity: 0.85; }

/* Prediction box */
.pred-case    { background:#fef2f2; border:2px solid #fca5a5; border-radius:12px; padding:1.2rem 1.5rem; }
.pred-control { background:#f0fdf4; border:2px solid #86efac; border-radius:12px; padding:1.2rem 1.5rem; }
.pred-label-case    { font-size:1.6rem; font-weight:800; color:#dc2626; }
.pred-label-control { font-size:1.6rem; font-weight:800; color:#059669; }

/* Metric card row */
.metric-row { display:flex; gap:12px; flex-wrap:wrap; margin:0.5rem 0 1rem; }
.mcard {
    flex:1; min-width:100px; background:white;
    border:1.5px solid #e2e8f0; border-radius:10px;
    padding:0.9rem 1rem; text-align:center;
    box-shadow:0 2px 8px rgba(0,0,0,0.04);
}
.mval  { font-size:1.45rem; font-weight:800; color:#4f46e5; }
.mlbl  { font-size:0.74rem; color:#64748b; margin-top:2px; }

/* SHAP table */
.shap-pos { color:#dc2626; font-weight:700; }
.shap-neg { color:#059669; font-weight:700; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  Data & Model (cached)
# ══════════════════════════════════════════
DATA_FILE   = "shap解释测试集.xlsx"
TARGET_COL  = "group"
LABEL_MAP   = {"case": 1, "control": 0}
FEATURES    = ["SIRT7", "T2_Flair_RunLengthNonUniformity_pons", "NFL"]
FEATURE_LABELS = {
    "SIRT7": "SIRT7",
    "T2_Flair_RunLengthNonUniformity_pons": "T2-Flair RunLengthNonUniformity (Pons)",
    "NFL": "NFL (Neurofilament Light Chain)",
}

@st.cache_resource(show_spinner="🌲 Training Random Forest model…")
def load_model():
    df = pd.read_excel(DATA_FILE, index_col=0)
    X  = df[FEATURES].copy()
    y  = df[TARGET_COL].map(LABEL_MAP)

    rf = RandomForestClassifier(
        n_estimators=100, criterion="entropy",
        max_features=1,   min_samples_leaf=14,
        random_state=42,  n_jobs=-1,
    )
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    sv_out    = explainer.shap_values(X)
    ev        = explainer.expected_value

    if isinstance(sv_out, list):
        sv = sv_out[1];   bv = ev[1] if isinstance(ev, (list, np.ndarray)) else ev
    elif sv_out.ndim == 3:
        sv = sv_out[:, :, 1]; bv = ev[1] if isinstance(ev, np.ndarray) and len(ev)==2 else ev
    else:
        sv = sv_out; bv = ev

    bv = float(np.array(bv).flat[0])
    return rf, explainer, X, y, sv, bv

def get_shap_single(explainer, X_row):
    sv_out = explainer.shap_values(X_row)
    if isinstance(sv_out, list):       return sv_out[1][0]
    elif sv_out.ndim == 3:             return sv_out[0, :, 1]
    return sv_out[0]

def fig2img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf

# ══════════════════════════════════════════
#  Load model once
# ══════════════════════════════════════════
rf, explainer, X_all, y_all, sv_all, base_val = load_model()

# ══════════════════════════════════════════
#  Header
# ══════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🌲 Random Forest + SHAP Clinical Calculator</h1>
  <p>Biomarker-based prediction & explainability · SIRT7 · T2-Flair RunLengthNonUniformity · NFL</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
#  Sidebar navigation
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    page = st.radio(
        "", 
        ["🔮 Predict & Explain", "📊 Model Evaluation",
         "🌐 Global SHAP", "📋 Validation Samples"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Model info**")
    st.caption(f"Training samples: **{len(X_all)}**")
    st.caption(f"Features: **{len(FEATURES)}**")
    st.caption(f"Algorithm: **Random Forest**")
    st.caption(f"Base value: **{base_val:.4f}**")
    st.markdown("---")
    st.caption("Built with Streamlit + SHAP")

# ══════════════════════════════════════════
#  PAGE 1 — Predict & Explain
# ══════════════════════════════════════════
if page == "🔮 Predict & Explain":

    st.subheader("🧪 Enter Sample Data")
    st.caption("Input standardised (z-scored) biomarker values for a new patient.")

    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        with st.form("predict_form"):
            st.markdown("##### Biomarker Values")
            sirt7   = st.number_input("SIRT7",
                                      value=0.000, step=0.001, format="%.4f",
                                      help="Standardised SIRT7 expression (z-score)")
            t2_flair = st.number_input("T2-Flair RunLengthNonUniformity (Pons)",
                                       value=0.000, step=0.001, format="%.4f",
                                       help="MRI radiomics feature (z-score)")
            nfl     = st.number_input("NFL (Neurofilament Light Chain)",
                                      value=0.000, step=0.001, format="%.4f",
                                      help="Standardised serum NFL level (z-score)")
            submitted = st.form_submit_button("🚀 Run Prediction & SHAP", use_container_width=True,
                                               type="primary")

        # Reference ranges
        with st.expander("📊 Reference ranges (from training set)", expanded=False):
            desc = X_all.describe().round(3)
            st.dataframe(desc, use_container_width=True)

    with col2:
        if submitted:
            sample = pd.DataFrame([[sirt7, t2_flair, nfl]], columns=FEATURES)
            pred_class = int(rf.predict(sample)[0])
            pred_prob  = rf.predict_proba(sample)[0]
            label      = "Case" if pred_class == 1 else "Control"

            # ── Prediction result ──
            if pred_class == 1:
                st.markdown(f"""
                <div class="pred-case">
                  <div class="pred-label-case">⚠️ {label}</div>
                  <div style="color:#7f1d1d;margin-top:4px;font-size:.9rem">
                    The model classifies this sample as <b>Case</b>.
                  </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-control">
                  <div class="pred-label-control">✅ {label}</div>
                  <div style="color:#14532d;margin-top:4px;font-size:.9rem">
                    The model classifies this sample as <b>Control</b>.
                  </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Probability bars
            c1, c2 = st.columns(2)
            c1.metric("P(Case)",    f"{pred_prob[1]*100:.1f}%")
            c2.metric("P(Control)", f"{pred_prob[0]*100:.1f}%")

            # Prob bar chart
            fig_pb, ax = plt.subplots(figsize=(5, 1.6))
            bars = ax.barh(["Control", "Case"],
                           [pred_prob[0], pred_prob[1]],
                           color=["#10b981","#ef4444"], height=0.5)
            ax.set_xlim(0, 1); ax.set_xlabel("Probability")
            ax.axvline(0.5, color="gray", lw=1, ls="--")
            for b, v in zip(bars, [pred_prob[0], pred_prob[1]]):
                ax.text(v + 0.01, b.get_y() + b.get_height()/2,
                        f"{v*100:.1f}%", va="center", fontsize=10, fontweight="bold")
            ax.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_pb, use_container_width=True)
            plt.close(fig_pb)

    # ── SHAP plots ──
    if submitted:
        st.divider()
        st.subheader("🔍 SHAP Explanation")

        sv_s  = np.round(get_shap_single(explainer, sample), 4)
        bv_r  = round(base_val, 4)
        dv_r  = np.round(sample.iloc[0].values, 4)

        exp_obj = shap.Explanation(
            values=sv_s, base_values=bv_r,
            data=dv_r, feature_names=FEATURES
        )

        col_w, col_f = st.columns(2, gap="large")

        with col_w:
            st.markdown("**💧 Waterfall Plot**")
            fig_wf, _ = plt.subplots()
            shap.plots.waterfall(exp_obj, show=False, max_display=10)
            plt.title("SHAP Waterfall (Your Sample)", fontsize=12, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_wf, use_container_width=True)
            plt.close(fig_wf)

        with col_f:
            st.markdown("**⚡ Force Plot**")
            fig_fp = plt.figure(figsize=(10, 3))
            shap.force_plot(bv_r, sv_s,
                            pd.Series(dv_r, index=FEATURES),
                            matplotlib=True, show=False)
            plt.title("SHAP Force Plot", fontsize=12, fontweight="bold", y=1.35)
            st.pyplot(fig_fp, use_container_width=True)
            plt.close(fig_fp)

        # SHAP breakdown table
        st.markdown("**📊 SHAP Feature Breakdown**")
        breakdown = sorted([
            {"Feature": f,
             "Input Value": round(float(v), 4),
             "SHAP Value":  round(float(s), 4),
             "Effect": "↑ Increases risk" if s >= 0 else "↓ Decreases risk"}
            for f, v, s in zip(FEATURES, dv_r, sv_s)
        ], key=lambda x: abs(x["SHAP Value"]), reverse=True)

        df_bd = pd.DataFrame(breakdown)

        def color_shap(val):
            if isinstance(val, float):
                color = "#dc2626" if val > 0 else "#059669"
                return f"color: {color}; font-weight: bold"
            return ""

        st.dataframe(
            df_bd.style.applymap(color_shap, subset=["SHAP Value"]),
            use_container_width=True, hide_index=True
        )

# ══════════════════════════════════════════
#  PAGE 2 — Model Evaluation
# ══════════════════════════════════════════
elif page == "📊 Model Evaluation":
    st.subheader("📈 Model Performance on Dataset")

    y_pred      = rf.predict(X_all)
    y_pred_prob = rf.predict_proba(X_all)[:, 1]
    auc         = roc_auc_score(y_all, y_pred_prob)
    rep         = classification_report(y_all, y_pred, output_dict=True)

    # Metrics
    acc  = rep["accuracy"] * 100
    pr1  = rep["1"]["precision"] * 100
    re1  = rep["1"]["recall"] * 100
    f1_1 = rep["1"]["f1-score"] * 100

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("AUC-ROC",          f"{auc:.3f}")
    m2.metric("Accuracy",         f"{acc:.1f}%")
    m3.metric("Precision (Case)", f"{pr1:.1f}%")
    m4.metric("Recall (Case)",    f"{re1:.1f}%")
    m5.metric("F1 (Case)",        f"{f1_1:.1f}%")

    st.divider()
    col_cm, col_roc = st.columns(2, gap="large")

    with col_cm:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_all, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Control", "Case"],
                    yticklabels=["Control", "Case"], ax=ax, annot_kws={"size":14})
        ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_roc:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y_all, y_pred_prob)
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.plot(fpr, tpr, color="darkorange", lw=2.5, label=f"AUC = {auc:.3f}")
        ax2.plot([0,1],[0,1], "navy", lw=1.5, ls="--", label="Random")
        ax2.fill_between(fpr, tpr, alpha=0.08, color="darkorange")
        ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
        ax2.set_title("ROC Curve", fontsize=13, fontweight="bold")
        ax2.legend(loc="lower right"); ax2.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    st.divider()
    st.markdown("**Full Classification Report**")
    rep_df = pd.DataFrame(rep).transpose().round(3)
    st.dataframe(rep_df, use_container_width=True)

# ══════════════════════════════════════════
#  PAGE 3 — Global SHAP
# ══════════════════════════════════════════
elif page == "🌐 Global SHAP":
    st.subheader("🌐 Global SHAP Analysis")
    st.caption("SHAP values computed on the full dataset.")

    # Feature importance table
    mean_abs = np.abs(sv_all).mean(0)
    imp_df = pd.DataFrame({
        "Feature":      FEATURES,
        "Mean |SHAP|":  np.round(mean_abs, 4),
    }).sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True)
    imp_df.index += 1

    col_tbl, col_bar = st.columns([1, 1.4], gap="large")

    with col_tbl:
        st.markdown("**Feature Importance Ranking**")
        st.dataframe(imp_df, use_container_width=True)

    with col_bar:
        st.markdown("**SHAP Bar Plot**")
        fig, _ = plt.subplots(figsize=(6, 3.5))
        shap.summary_plot(sv_all, X_all, plot_type="bar", show=False, color="#5865F2")
        plt.title("Feature Importance (SHAP)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    col_bee, col_dep = st.columns(2, gap="large")

    with col_bee:
        st.markdown("**SHAP Beeswarm Plot**")
        fig, _ = plt.subplots(figsize=(6, 4))
        shap.summary_plot(sv_all, X_all, show=False)
        plt.title("Feature Impact Distribution", fontsize=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_dep:
        st.markdown("**SHAP Dependence Plot**")
        top_feat = FEATURES[int(np.argsort(mean_abs)[-1])]
        sel_feat = st.selectbox("Select feature for dependence plot:",
                                FEATURES, index=FEATURES.index(top_feat))
        fig, ax = plt.subplots(figsize=(6, 4))
        shap.dependence_plot(sel_feat, sv_all, X_all,
                             interaction_index="auto", show=False, ax=ax)
        ax.set_title(f"Dependence: {sel_feat}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ══════════════════════════════════════════
#  PAGE 4 — Validation Samples
# ══════════════════════════════════════════
elif page == "📋 Validation Samples":
    st.subheader("📋 Explore Dataset Samples")
    st.caption(f"Browse any of the {len(X_all)} samples. View prediction + SHAP explanation.")

    col_ctrl, _ = st.columns([1, 2])
    with col_ctrl:
        idx = st.slider("Sample index", min_value=0,
                        max_value=len(X_all)-1, value=0, step=1)
        st.caption(f"Showing sample **#{idx}** (0-based index)")

    # Get data
    sv_s    = np.round(sv_all[idx], 4)
    bv_r    = round(base_val, 4)
    dv_r    = np.round(X_all.iloc[idx].values, 4)
    pred    = int(rf.predict(X_all.iloc[[idx]])[0])
    prob    = rf.predict_proba(X_all.iloc[[idx]])[0]
    true_l  = int(y_all.iloc[idx])
    correct = pred == true_l

    col_info, col_feat = st.columns([1, 1.2], gap="large")

    with col_info:
        label_str   = "Case"    if pred   == 1 else "Control"
        true_str    = "Case"    if true_l == 1 else "Control"
        if pred == 1:
            st.markdown(f"""
            <div class="pred-case">
              <div class="pred-label-case">⚠️ Predicted: {label_str}</div>
              <div style="color:#7f1d1d;margin-top:6px">
                True label: <b>{true_str}</b> &nbsp;
                {"✅ Correct" if correct else "❌ Wrong"}
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-control">
              <div class="pred-label-control">✅ Predicted: {label_str}</div>
              <div style="color:#14532d;margin-top:6px">
                True label: <b>{true_str}</b> &nbsp;
                {"✅ Correct" if correct else "❌ Wrong"}
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("P(Case)",    f"{prob[1]*100:.1f}%")
        c2.metric("P(Control)", f"{prob[0]*100:.1f}%")

    with col_feat:
        st.markdown("**Feature values for this sample**")
        feat_df = pd.DataFrame({
            "Feature":       FEATURES,
            "Value":         np.round(dv_r, 4),
            "SHAP Value":    sv_s,
            "Effect": ["↑ Increases risk" if v >= 0 else "↓ Decreases risk" for v in sv_s],
        }).sort_values("SHAP Value", key=abs, ascending=False).reset_index(drop=True)
        feat_df.index += 1

        def color_shap_val(val):
            if isinstance(val, (int, float, np.floating)):
                return f"color: {'#dc2626' if val > 0 else '#059669'}; font-weight: bold"
            return ""

        st.dataframe(
            feat_df.style.applymap(color_shap_val, subset=["SHAP Value"]),
            use_container_width=True, hide_index=True
        )

    st.divider()

    col_wf, col_fp = st.columns(2, gap="large")

    exp_obj = shap.Explanation(
        values=sv_s, base_values=bv_r,
        data=dv_r, feature_names=FEATURES
    )

    with col_wf:
        st.markdown(f"**💧 Waterfall Plot — Sample #{idx}**")
        fig, _ = plt.subplots()
        shap.plots.waterfall(exp_obj, show=False, max_display=10)
        plt.title(f"SHAP Waterfall (Sample #{idx})", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_fp:
        st.markdown(f"**⚡ Force Plot — Sample #{idx}**")
        fig2 = plt.figure(figsize=(10, 3))
        shap.force_plot(bv_r, sv_s,
                        pd.Series(dv_r, index=FEATURES),
                        matplotlib=True, show=False)
        plt.title(f"SHAP Force Plot (Sample #{idx})", fontsize=11,
                  fontweight="bold", y=1.35)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)
