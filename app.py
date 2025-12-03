import streamlit as st
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor, DMatrix
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# 1. Configuration & Style
# -----------------------
st.set_page_config(
    page_title="Medical Cost Explorer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set a modern plotting style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

TARGET_COL = "annual_medical_cost"
ID_COL = "person_id"
LEAKY_COLS = ["annual_premium", "monthly_premium"]

# -----------------------
# 2. Helper Functions
# -----------------------
def make_ohe():
    """Create OneHotEncoder based on sklearn version compatibility."""
    ver = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    if ver >= (1, 2):
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def evaluate(y_true, y_pred):
    """Calculate regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def small_fig(size=(10, 5)):
    """Create a matplotlib figure optimized for Streamlit."""
    fig, ax = plt.subplots(figsize=size, dpi=100)
    return fig, ax

def compute_raw_shap(pipeline, X):
    """Compute raw (one-hot encoded level) SHAP contributions."""
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    X_trans = np.asarray(prep.transform(X))
    
    # --- FIX: Convert numpy array to python list for XGBoost ---
    # This fixes the TypeError: Expecting a sequence of strings...
    feat_names = prep.get_feature_names_out().tolist()

    booster = model.get_booster()
    
    # XGBoost requires feature_names to be a list of strings
    dm = DMatrix(X_trans, feature_names=feat_names)
    contribs = booster.predict(dm, pred_contribs=True)  # Shape: [n_samples, n_features + 1]

    return contribs, feat_names, prep

def aggregate_shap_by_feature(contribs, prep):
    """
    Aggregate SHAP values from One-Hot encoded columns back to original features.
    """
    n, d_plus1 = contribs.shape
    d = d_plus1 - 1
    contribs_no_bias = contribs[:, :-1]
    bias = contribs[:, -1:]  # [n, 1]

    base_feature_names = []
    idx_groups = []  # List of index groups corresponding to each base feature

    # ColumnTransformer structure: ('cat', ohe, cat_cols), ('num', 'passthrough', num_cols)
    cat_cols = prep.transformers_[0][2]
    cat_enc = prep.named_transformers_["cat"]
    cat_categories = cat_enc.categories_

    idx = 0
    # 1. Handle categorical features
    for col, cats in zip(cat_cols, cat_categories):
        k = len(cats)
        base_feature_names.append(col)
        idx_groups.append(list(range(idx, idx + k)))
        idx += k

    # 2. Handle numeric features
    num_cols = prep.transformers_[1][2]
    for col in num_cols:
        base_feature_names.append(col)
        idx_groups.append([idx])
        idx += 1

    assert idx == d, "Feature index mismatch during SHAP aggregation."

    # Aggregate values
    agg = np.zeros((n, len(idx_groups)))
    for j, group in enumerate(idx_groups):
        agg[:, j] = contribs_no_bias[:, group].sum(axis=1)

    contribs_agg = np.concatenate([agg, bias], axis=1)
    return contribs_agg, np.array(base_feature_names)

def compute_grouped_shap(pipeline, X):
    """Public API: Compute SHAP values aggregated by original feature names."""
    contribs_raw, feat_names, prep = compute_raw_shap(pipeline, X)
    contribs_agg, base_names = aggregate_shap_by_feature(contribs_raw, prep)
    return contribs_agg, base_names

def plot_global_shap(contribs, feature_names, top_k=12):
    """Plot global feature importance based on mean absolute SHAP value."""
    contribs_no_bias = contribs[:, :-1]
    mean_abs = np.abs(contribs_no_bias).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]

    fig, ax = small_fig()
    sns.barplot(x=mean_abs[order][::-1], y=np.array(feature_names)[order][::-1], ax=ax, palette="viridis")
    ax.set_xlabel("Mean |SHAP contribution|")
    ax.set_title("Global Feature Importance")
    sns.despine()
    fig.tight_layout()
    return fig

def plot_local_shap(contribs, feature_names, idx=0, top_k=12):
    """Plot local explanation for a single prediction."""
    row = contribs[idx, :-1]
    bias = contribs[idx, -1]
    pred = bias + row.sum()

    order = np.argsort(np.abs(row))[::-1][:top_k]
    vals = row[order]
    labels = np.array(feature_names)[order]

    fig, ax = small_fig()
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
    ax.barh(range(len(order)), vals[::-1], color=colors[::-1])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels[::-1])
    ax.axvline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title(f"Local Explanation\nBias={bias:.1f}, Predicted={pred:.1f}")
    ax.set_xlabel("SHAP contribution")
    sns.despine()
    fig.tight_layout()
    return fig

def group_mae(df_features, y_true, y_pred, group_col):
    """Calculate MAE for subgroups."""
    tmp = pd.DataFrame({
        group_col: df_features[group_col].reset_index(drop=True),
        "y_true": y_true.reset_index(drop=True),
        "y_pred": pd.Series(y_pred).reset_index(drop=True),
    })
    return tmp.groupby(group_col).apply(
        lambda t: mean_absolute_error(t["y_true"], t["y_pred"])
    ).reset_index(name="MAE")

def plot_group_mae(df_group, group_col, title):
    fig, ax = small_fig()
    sns.barplot(data=df_group, x=group_col, y="MAE", ax=ax, palette="rocket")
    ax.set_title(title)
    ax.set_ylabel("Mean Absolute Error")
    ax.tick_params(axis="x", rotation=30)
    sns.despine()
    fig.tight_layout()
    return fig

def recommend_plan(pred_cost):
    if pred_cost < 980:
        return {
            "profile": "Low Utilization Profile",
            "insight": "Predicted costs are low. A High-Deductible Health Plan (HDHP) with lower premiums may be cost-effective for you."
        }
    elif pred_cost < 1800:
        return {
            "profile": "Moderate Utilization Profile",
            "insight": "Predicted costs are average. A balanced plan with moderate deductibles and copays is likely appropriate."
        }
    else:
        return {
            "profile": "High Utilization Profile",
            "insight": "Predicted costs are high. Prioritize plans with Low Deductibles and lower Out-of-Pocket Maximums, even if premiums are higher."
        }

def build_cohort_controls(df, cat_cols, key_prefix):
    """
    Render multiselect controls in an expander to filter the dataframe.
    """
    mask = pd.Series(True, index=df.index)
    with st.expander("🔍 Filter Cohort (Data Segmentation)", expanded=False):
        cols = st.columns(2)
        for i, col in enumerate(cat_cols):
            options = sorted(df[col].dropna().unique().tolist())
            if not options:
                continue
            with cols[i % 2]:
                selected = st.multiselect(
                    f"Filter by {col}",
                    options,
                    default=options,
                    key=f"{key_prefix}_{col}",
                )
            if len(selected) < len(options):
                mask &= df[col].isin(selected)
    return df[mask]

# -----------------------
# 3. Data & Model Loading
# -----------------------
@st.cache_data
def load_data(path: str = "medical_insurance.csv"):
    return pd.read_csv(path)

@st.cache_resource
def train_model(df: pd.DataFrame):
    df = df.copy()

    drop_cols = [ID_COL, TARGET_COL] + LEAKY_COLS
    feat_cols = [c for c in df.columns if c not in drop_cols]

    X_all = df[feat_cols]
    y_all = df[TARGET_COL]

    cat_cols = X_all.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X_all.select_dtypes(exclude=["object"]).columns.tolist()

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", make_ohe(), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )

    pipe = Pipeline(steps=[("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)

    y_pred_test = pipe.predict(X_test)
    metrics = evaluate(y_test, y_pred_test)

    info = {
        "pipe": pipe,
        "df": df,
        "X_all": X_all,
        "y_all": y_all,
        "feat_cols": feat_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "metrics": metrics,
    }
    return info

# -----------------------
# 4. UI Components
# -----------------------
COLUMN_METADATA = {
    "person_id": {"label": "Person ID", "help": "Unique identifier for each individual"},
    "age": {"label": "Age", "help": "Age of the individual (18–90 years)"},
    "sex": {"label": "Sex", "help": "Gender (Male/Female)"},
    "region": {"label": "Region", "help": "Geographic region"},
    "urban_rural": {"label": "Urban/Rural", "help": "Whether the person lives in an urban or rural area"},
    "income": {"label": "Annual Income ($)", "help": "Annual income (USD)"},
    "education": {"label": "Education", "help": "Education attainment"},
    "marital_status": {"label": "Marital Status", "help": "Marital status"},
    "employment_status": {"label": "Employment Status", "help": "Employment type/status"},
    "household_size": {"label": "Household Size", "help": "Number of people in the household"},
    "dependents": {"label": "Dependents", "help": "Number of financial dependents"},
    "bmi": {"label": "BMI", "help": "Body Mass Index value"},
    "smoker": {"label": "Smoker", "help": "Smoking status (Yes/No)"},
    "alcohol_freq": {"label": "Alcohol Frequency", "help": "Frequency of alcohol consumption"},
    "visits_last_year": {"label": "Visits Last Year", "help": "Number of healthcare provider visits in the last year"},
    "hospitalizations_last_3yrs": {"label": "Hospitalizations (3yrs)", "help": "Number of hospitalizations in the past three years"},
    "days_hospitalized_last_3yrs": {"label": "Days Hospitalized (3yrs)", "help": "Total days spent in hospital over the past three years"},
    "medication_count": {"label": "Medication Count", "help": "Number of active medications prescribed"},
    "systolic_bp": {"label": "Systolic BP", "help": "Systolic blood pressure (mmHg)"},
    "diastolic_bp": {"label": "Diastolic BP", "help": "Diastolic blood pressure (mmHg)"},
    "ldl": {"label": "LDL Cholesterol", "help": "LDL cholesterol level (mg/dL)"},
    "hba1c": {"label": "HbA1c", "help": "Hemoglobin A1c percentage (indicator of blood sugar control)"},
    "plan_type": {"label": "Plan Type", "help": "Type of insurance plan (e.g., HMO, PPO, EPO)"},
    "network_tier": {"label": "Network Tier", "help": "Insurance network tier (Basic, Silver, Gold, Platinum)"},
    "deductible": {"label": "Deductible ($)", "help": "Annual deductible amount in USD"},
    "copay": {"label": "Copay ($)", "help": "Copayment amount per healthcare service"},
    "policy_term_years": {"label": "Policy Term (Years)", "help": "Length of the insurance policy in years"},
    "policy_changes_last_2yrs": {"label": "Policy Changes (2yrs)", "help": "Number of times the policy was modified in the past two years"},
    "provider_quality": {"label": "Provider Quality", "help": "Quality rating of the primary care provider/insurer"},
    "risk_score": {"label": "Risk Score", "help": "Calculated health risk score (normalized)"},
    "annual_medical_cost": {"label": "Annual Medical Cost", "help": "Total annual medical cost in USD"},
    "annual_premium": {"label": "Annual Premium", "help": "Annual insurance premium in USD"},
    "monthly_premium": {"label": "Monthly Premium", "help": "Monthly insurance premium in USD"},
    "claims_count": {"label": "Claims Count", "help": "Number of insurance claims filed in a year"},
    "avg_claim_amount": {"label": "Avg Claim Amount ($)", "help": "Average amount per claim in USD"},
    "total_claims_paid": {"label": "Total Claims Paid ($)", "help": "Total value of claims paid in USD"},
    "chronic_count": {"label": "Chronic Conditions Count", "help": "Number of chronic conditions diagnosed"},
    "hypertension": {"label": "Hypertension", "help": "Indicator for diagnosed hypertension"},
    "diabetes": {"label": "Diabetes", "help": "Indicator for diabetes diagnosis"},
    "asthma": {"label": "Asthma", "help": "Indicator for asthma diagnosis"},
    "copd": {"label": "COPD", "help": "Indicator for Chronic Obstructive Pulmonary Disease"},
    "cardiovascular_disease": {"label": "Cardiovascular Disease", "help": "Presence of cardiovascular disease"},
    "cancer_history": {"label": "Cancer History", "help": "History of cancer diagnosis"},
    "kidney_disease": {"label": "Kidney Disease", "help": "Indicator for chronic kidney disease"},
    "liver_disease": {"label": "Liver Disease", "help": "Indicator for liver disease"},
    "arthritis": {"label": "Arthritis", "help": "Indicator for arthritis diagnosis"},
    "mental_health": {"label": "Mental Health Condition", "help": "Presence of a diagnosed mental health condition"},
    "proc_imaging_count": {"label": "Imaging Procedures", "help": "Number of imaging procedures (e.g., X-ray, MRI, CT scans) performed in a year"},
    "proc_surgery_count": {"label": "Surgical Procedures", "help": "Number of surgical procedures undergone"},
    "proc_physio_count": {"label": "Physio/Psych Procedures", "help": "Number of psychiatric/psychological procedures or sessions"},
    "proc_consult_count": {"label": "Specialist Consultations", "help": "Number of specialist consultations (e.g., cardiologist, oncologist)"},
    "proc_lab_count": {"label": "Lab Tests", "help": "Number of laboratory diagnostic tests taken"},
    "is_high_risk": {"label": "High Risk", "help": "Binary indicator if the individual is classified as high health risk"},
    "had_major_procedure": {"label": "Major Procedure (Last Year)", "help": "Indicator if the person had a major medical event (e.g., surgery, hospitalization) in the last year"}
}

def build_user_input(df: pd.DataFrame, feat_cols, cat_cols, num_cols):
    st.sidebar.header("📝 User Input Profile")
    st.sidebar.info("Adjust the values below to predict medical costs.")

    # 1. Define feature groups for organization
    groups = {
        "👤 Demographics": ["age", "sex", "region", "urban_rural", "income", "education", "marital_status", "employment_status", "household_size", "dependents"],
        "❤️ Health Status": ["bmi", "smoker", "alcohol_freq", "systolic_bp", "diastolic_bp", "ldl", "hba1c", "chronic_count", "is_high_risk"],
        "📋 Medical History": ["hypertension", "diabetes", "asthma", "copd", "cardiovascular_disease", "cancer_history", "kidney_disease", "liver_disease", "arthritis", "mental_health", "had_major_procedure"],
        "🏥 Utilization": ["visits_last_year", "hospitalizations_last_3yrs", "days_hospitalized_last_3yrs", "medication_count", "proc_imaging_count", "proc_surgery_count", "proc_physio_count", "proc_consult_count", "proc_lab_count"],
        "🛡️ Insurance & Claims": ["plan_type", "network_tier", "deductible", "copay", "policy_term_years", "policy_changes_last_2yrs", "provider_quality", "risk_score", "claims_count", "avg_claim_amount", "total_claims_paid"]
    }

    # 2. Identify binary columns (0/1)
    binary_cols = [
        "hypertension", "diabetes", "asthma", "copd", "cardiovascular_disease", 
        "cancer_history", "kidney_disease", "liver_disease", "arthritis", 
        "mental_health", "is_high_risk", "had_major_procedure"
    ]

    # 3. Track handled columns to catch any remaining ones
    handled_cols = set([c for g in groups.values() for c in g])
    others = [c for c in feat_cols if c not in handled_cols]
    if others:
        groups["Other Features"] = others

    data = {}
    # Iterate through groups to create expanders
    for i, (group_name, cols) in enumerate(groups.items()):
        valid_cols = [c for c in cols if c in feat_cols]
        if not valid_cols:
            continue
        
        with st.sidebar.expander(group_name, expanded=(i == 0)):
            c1, c2 = st.columns(2)
            for idx, col in enumerate(valid_cols):
                with (c1 if idx % 2 == 0 else c2):
                    # Get metadata for label and tooltip
                    meta = COLUMN_METADATA.get(col, {"label": col, "help": ""})
                    label = meta["label"]
                    help_text = f"{col}: {meta['help']}" if meta['help'] else col

                    if col in cat_cols:
                        options = sorted(df[col].dropna().unique().tolist())
                        if not options: options = ["Unknown"]
                        data[col] = st.selectbox(label, options, index=0, help=help_text)
                    
                    elif col in binary_cols:
                        # Use Selectbox for binary to be consistent with categorical inputs
                        # Map 0 -> No, 1 -> Yes
                        default_val = int(df[col].mode()[0]) if not df[col].isnull().all() else 0
                        # Display as Yes/No, but store as 0/1
                        val_str = st.selectbox(
                            label, 
                            ["No", "Yes"], 
                            index=default_val, 
                            help=help_text
                        )
                        data[col] = 1 if val_str == "Yes" else 0
                    
                    elif col in num_cols:
                        col_data = df[col].dropna()
                        if col_data.empty:
                            min_val, max_val, med_val = 0.0, 100.0, 50.0
                        else:
                            min_val = float(col_data.min())
                            max_val = float(col_data.max())
                            med_val = float(col_data.median())

                        # Determine if we should treat this as an integer field
                        is_explicit_int = col in ["age", "income", "household_size", "dependents", "visits_last_year"]
                        is_data_int = col_data.dtype.kind in 'iu'
                        
                        if is_explicit_int or is_data_int:
                            min_val = int(min_val)
                            max_val = int(max_val)
                            med_val = int(med_val)
                            step = 1
                        else:
                            step = (max_val - min_val) / 100.0 if max_val > min_val else 1.0

                        # Validation Callback
                        def validate_input(c=col, mn=min_val, mx=max_val):
                            val = st.session_state[c]
                            if val < mn:
                                st.session_state[c] = mn
                            elif val > mx:
                                st.session_state[c] = mx

                        # Initialize session state if needed
                        if col not in st.session_state:
                            st.session_state[col] = med_val

                        # Use number_input without strict min/max to allow typing, then clamp via callback
                        data[col] = st.number_input(
                            label,
                            value=st.session_state[col],
                            step=step,
                            key=col,
                            on_change=validate_input,
                            help=help_text
                        )

    # st.markdown("---")
    # submitted = st.form_submit_button("🚀 Predict Cost", type="primary", use_container_width=True)

    user_df = pd.DataFrame([data])
    return user_df, True

# -----------------------
# 5. Main Application
# -----------------------
def main():
    st.title("🏥 Medical Insurance Cost Explorer")
    st.markdown("A unified dashboard for **prediction**, **explanation**, and **fairness analysis** using XGBoost.")

    df = load_data()
    info = train_model(df)
    pipe = info["pipe"]
    feat_cols = info["feat_cols"]
    cat_cols = info["cat_cols"]
    num_cols = info["num_cols"]

    # --- Metrics ---
    st.markdown("##### 📊 Model Performance (Test Set)")
    m1, m2, m3 = st.columns(3)
    metrics = info["metrics"]
    m1.metric("MAE", f"${metrics['MAE']:,.2f}")
    m2.metric("RMSE", f"${metrics['RMSE']:,.2f}")
    m3.metric("R² Score", f"{metrics['R2']:.3f}")
    st.divider()

    user_df, _ = build_user_input(df, feat_cols, cat_cols, num_cols)

    # --- Tabs ---
    tab_pred, tab_shap, tab_global, tab_fair = st.tabs(
        ["💡 Prediction & Plan", "🔍 SHAP Explanation", "📈 Global Insights", "⚖️ Fairness"]
    )

    # 1. Prediction
    with tab_pred:
        st.subheader("Prediction Result")
        pred_cost = float(pipe.predict(user_df)[0])
        rec = recommend_plan(pred_cost)

        c1, c2 = st.columns(2)
        with c1:
            st.info("**Predicted Annual Cost**")
            st.header(f"${pred_cost:,.2f}")
        with c2:
            st.success("**Utilization Profile**")
            st.markdown(f"**{rec['profile']}**")
            st.write(rec['insight'])

        with st.expander("View Input Data Details"):
            st.dataframe(user_df, hide_index=True)

    # 2. SHAP (Stacked Layout)
    with tab_shap:
        st.subheader("Model Explainability (SHAP)")

        st.markdown("#### 1. Global Feature Importance")
        st.caption("Which features drive costs most across the selected population?")
        
        df_for_shap = df[feat_cols + [TARGET_COL]].copy()
        df_cohort = build_cohort_controls(df_for_shap, cat_cols, key_prefix="shap")
        X_cohort = df_cohort[feat_cols]

        if len(X_cohort) == 0:
            st.warning("No data available with current filters.")
        else:
            max_shap_n = 2000
            if len(X_cohort) > max_shap_n:
                idx = np.random.RandomState(42).choice(len(X_cohort), size=max_shap_n, replace=False)
                X_shap = X_cohort.iloc[idx]
            else:
                X_shap = X_cohort

            contribs_group, base_names = compute_grouped_shap(pipe, X_shap)
            fig_global = plot_global_shap(contribs_group, base_names, top_k=12)
            st.pyplot(fig_global, use_container_width=True)

        st.divider()

        st.markdown("#### 2. Local Explanation")
        st.caption("Why did the model predict this specific cost for the **current user** defined in the sidebar?")
        contribs_user, base_names_user = compute_grouped_shap(pipe, user_df)
        fig_local = plot_local_shap(contribs_user, base_names_user, idx=0, top_k=12)
        st.pyplot(fig_local, use_container_width=True)

    # 3. Global Insights
    with tab_global:
        st.subheader("Population Insights")
        df_for_gi = df.copy()
        df_cohort_gi = build_cohort_controls(df_for_gi, cat_cols, key_prefix="gi")
        st.caption(f"Current Cohort Size: {len(df_cohort_gi)} records")

        plot_type = st.selectbox(
            "Select Visualization Type",
            ["Boxplot (Category vs Numeric)", "Scatter (Numeric vs Numeric)", "Correlation Heatmap"]
        )

        if plot_type.startswith("Boxplot"):
            c1, c2 = st.columns(2)
            with c1:
                cat_choice = st.selectbox("X-Axis (Categorical)", cat_cols)
            num_candidates = [c for c in num_cols + [TARGET_COL] if c in df_cohort_gi.columns and not pd.api.types.is_bool_dtype(df_cohort_gi[c])]
            with c2:
                default_idx = num_candidates.index(TARGET_COL) if TARGET_COL in num_candidates else 0
                num_choice = st.selectbox("Y-Axis (Numeric)", num_candidates, index=default_idx)

            fig, ax = small_fig((8, 5))
            sns.boxplot(data=df_cohort_gi, x=cat_choice, y=num_choice, showfliers=False, ax=ax, palette="pastel")
            ax.set_title(f"Distribution of {num_choice} by {cat_choice}")
            st.pyplot(fig, use_container_width=True)

        elif plot_type.startswith("Scatter"):
            c1, c2, c3 = st.columns(3)
            num_candidates = [c for c in num_cols + [TARGET_COL] if c in df_cohort_gi.columns]
            with c1: x_choice = st.selectbox("X-Axis", num_candidates, index=0)
            with c2: y_choice = st.selectbox("Y-Axis", num_candidates, index=num_candidates.index(TARGET_COL) if TARGET_COL in num_candidates else 0)
            with c3: hue_choice = st.selectbox("Color By", ["None"] + cat_cols)

            fig, ax = small_fig((8, 5))
            data_sample = df_cohort_gi.sample(min(3000, len(df_cohort_gi)), random_state=42)
            if hue_choice == "None":
                sns.scatterplot(data=data_sample, x=x_choice, y=y_choice, alpha=0.6, ax=ax)
            else:
                sns.scatterplot(data=data_sample, x=x_choice, y=y_choice, hue=hue_choice, alpha=0.6, ax=ax)
            st.pyplot(fig, use_container_width=True)

        else:
            num_candidates = [c for c in num_cols + [TARGET_COL] if c in df_cohort_gi.columns]
            selected = st.multiselect("Features", num_candidates, default=num_candidates[:5])
            if len(selected) >= 2:
                fig, ax = small_fig((8, 6))
                sns.heatmap(df_cohort_gi[selected].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
                st.pyplot(fig, use_container_width=True)

    # 4. Fairness (Stacked Layout)
    with tab_fair:
        st.subheader("⚖️ Model Fairness Analysis")
        st.markdown("Evaluate model performance consistency across different demographic groups.")

        df_for_fair = df[feat_cols + [TARGET_COL]].copy()
        df_cohort_fair = build_cohort_controls(df_for_fair, cat_cols, key_prefix="fair")
        X_fair = df_cohort_fair[feat_cols]
        y_fair = df_cohort_fair[TARGET_COL]

        if len(X_fair) == 0:
            st.warning("No data available.")
        else:
            y_pred_fair = pipe.predict(X_fair)

            # Identify 'smoker' index if available, else default to 0
            smoker_idx = cat_cols.index("smoker") if "smoker" in cat_cols else 0
            group_col = st.selectbox("Select Grouping Feature", cat_cols, index=smoker_idx)
            
            fair_df = group_mae(X_fair, y_fair, y_pred_fair, group_col)

            # Visualization on TOP (Visual Appeal)
            st.markdown(f"#### 1. MAE Visualization by {group_col}")
            fig = plot_group_mae(fair_df, group_col, f"Mean Absolute Error by {group_col}")
            st.pyplot(fig, use_container_width=True)
            
            st.divider()

            # Data Table on BOTTOM
            st.markdown(f"#### 2. MAE Data by {group_col}")
            st.dataframe(fair_df, hide_index=True, use_container_width=True)

if __name__ == "__main__":
    main()