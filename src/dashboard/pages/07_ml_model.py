"""
ML Model Page — StayWise Dashboard.
Tabs for Classification (Churn Prediction), Clustering (Segmentation), 
and Association Rules (Behavior Patterns).
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.warehouse.sqlite_client import query

st.set_page_config(page_title="ML Models", layout="wide")
st.title("🤖 Machine Learning Studio")
st.caption("Train and evaluate predictive models directly on the latest warehouse data.")

@st.cache_data(ttl=60)
def load_silver():
    return query("SELECT * FROM silver_customers")

try:
    silver = load_silver()
except Exception as e:
    st.error(f"Failed to load silver_customers: {e}")
    st.stop()

# ── 3 Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🎯 Classification (Churn)", 
    "🗺️ Clustering (Segments)", 
    "🔗 Association Rules"
])


# ── TAB 1: Classification ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Random Forest Churn Predictor")
    
    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        if st.button("🚀 Train Model", type="primary", use_container_width=True):
            with st.spinner("Training GBM on silver_customers..."):
                from src.ml.train import train_model, NUM_FEATURES, CAT_FEATURES
                from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
                
                model, preprocessor, X_test_pp, y_test = train_model(silver)
                
                y_pred = model.predict(X_test_pp)
                y_proba = model.predict_proba(X_test_pp)[:, 1]
                
                features = NUM_FEATURES + CAT_FEATURES
                importance = pd.DataFrame({
                    'feature': features,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                metrics = {
                    'auc': roc_auc_score(y_test, y_proba),
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred, zero_division=0),
                    'recall': recall_score(y_test, y_pred, zero_division=0),
                    'f1': f1_score(y_test, y_pred, zero_division=0),
                    'n_estimators': model.n_estimators,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                    'importance': importance,
                    'fpr': roc_curve(y_test, y_proba)[0].tolist(),
                    'tpr': roc_curve(y_test, y_proba)[1].tolist()
                }
                
                st.session_state['ml_metrics'] = metrics
                st.success("Training complete! Evaluation metrics generated.")
    
    with col_info:
        st.info("Predicts `Churn` probability using numerical and categorical features.")
    
    st.divider()

    # Load from session state if available, else check disk
    metrics = st.session_state.get('ml_metrics')
    if not metrics:
        import pathlib
        from config.settings import BASE_DIR
        m_path = pathlib.Path(BASE_DIR) / "models" / "churn_model.pkl"
        p_path = pathlib.Path(BASE_DIR) / "models" / "preprocessor.pkl"
        
        if m_path.exists() and p_path.exists():
            st.info("Model loaded from disk. Run 'Train Model' to see full evaluation charts on the holdout set.")
        else:
            st.warning("No model trained yet. Click 'Train Model' to begin.")
            
    if metrics:
        # 1. Metric Cards
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("AUC-ROC",  f"{metrics['auc']:.4f}")
        c2.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c3.metric("Precision",f"{metrics['precision']:.4f}")
        c4.metric("Recall",   f"{metrics['recall']:.4f}")
        c5.metric("F1 Score", f"{metrics['f1']:.4f}")
        c6.metric("Estimators", f"{metrics['n_estimators']}")
        
        st.divider()
        
        # 2. Charts (2 columns)
        col_charts1, col_charts2 = st.columns(2)
        
        with col_charts1:
            st.markdown("#### Feature Importance (Top 10)")
            top10 = metrics['importance'].head(10).sort_values('importance', ascending=True)
            fig_fi = px.bar(
                top10, x='importance', y='feature', orientation='h',
                color='importance', color_continuous_scale='Blues',
            )
            fig_fi.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_fi, use_container_width=True)

        with col_charts2:
            st.markdown("#### Confusion Matrix (Test Set)")
            cm = metrics['confusion_matrix']
            fig_cm = px.imshow(
                cm, text_auto=True, color_continuous_scale='Blues',
                labels=dict(x='Predicted', y='Actual'),
                x=['Not Churned', 'Churned'], y=['Not Churned', 'Churned']
            )
            fig_cm.update_layout(height=400)
            st.plotly_chart(fig_cm, use_container_width=True)
            
        # 3. ROC Curve
        st.markdown("#### ROC Curve")
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=metrics['fpr'], y=metrics['tpr'], 
                                     name=f"ROC (AUC = {metrics['auc']})", 
                                     line=dict(color='blue', width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], 
                                     name='Random Guess', 
                                     line=dict(color='red', width=2, dash='dash')))
        fig_roc.update_layout(
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=400, width=600
        )
        st.plotly_chart(fig_roc)


# ── TAB 2: Clustering ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("K-Means Customer Segmentation")
    
    col_k, col_btn2, col_info2 = st.columns([1, 1, 3])
    with col_k:
        n_clusters = st.number_input("Number of Clusters (k)", min_value=2, max_value=8, value=4)
    with col_btn2:
        st.write("") # spacing
        st.write("")
        if st.button("🪐 Run Clustering", use_container_width=True):
            with st.spinner(f"Running K-Means (k={n_clusters})..."):
                from src.ml.cluster import train_clusters
                cluster_results = train_clusters(silver, n_clusters=n_clusters)
                st.session_state['cluster_results'] = cluster_results
                st.success("Clustering complete! Gold layer updated.")
    with col_info2:
        st.write("")
        st.write("")
        st.info("Groups customers by behavioral similarity. Updates `cluster_id` in gold layer.")
        
    st.divider()
    
    clus = st.session_state.get('cluster_results')
    if clus:
        col_c1, col_c2 = st.columns([3, 2])
        
        with col_c1:
            st.markdown(f"#### PCA Scatter Plot (Var Explained: {clus['variance_explained'].sum():.1%})")
            df_scatter = clus['scatter_df']
            # Make cluster label discrete string for coloring
            df_scatter['Cluster'] = "Cluster " + df_scatter['cluster_label'].astype(str)
            fig_pca = px.scatter(
                df_scatter, x='pca_x', y='pca_y', color='Cluster',
                hover_data=['CustomerID', 'Churn', 'TenureGroup', 'MaritalStatus'],
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig_pca.update_layout(height=450)
            st.plotly_chart(fig_pca, use_container_width=True)
            
        with col_c2:
            st.markdown("#### Churn Rate per Cluster")
            df_churn = clus['churn_rate']
            df_churn['Cluster'] = "Cluster " + df_churn['cluster_label'].astype(str)
            fig_cc = px.bar(
                df_churn, x='Cluster', y='churn_rate', color='Cluster',
                text='churn_rate', hover_data=['size'],
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig_cc.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_cc.update_layout(height=450, showlegend=False, yaxis_title='Churn Rate %')
            st.plotly_chart(fig_cc, use_container_width=True)
            
        st.markdown("#### Cluster Profiles (Centroids)")
        profile_styled = clus['profiles'].style.background_gradient(cmap='Blues')
        st.dataframe(profile_styled, use_container_width=True)


# ── TAB 3: Association Rules ──────────────────────────────────────────────────
with tab3:
    st.subheader("Market Basket / Behavior Association Rules")
    
    col_sup, col_conf, col_btn3, _ = st.columns([1, 1, 1, 2])
    with col_sup:
        min_sup = st.slider("Min Support", 0.01, 0.20, 0.05, 0.01)
    with col_conf:
        min_conf = st.slider("Min Confidence", 0.10, 0.80, 0.40, 0.05)
    with col_btn3:
        st.write("")
        st.write("")
        if st.button("🔗 Run Apriori", use_container_width=True):
            with st.spinner("Mining frequent patterns via mlxtend..."):
                try:
                    from src.ml.association import run_association_rules
                    rules = run_association_rules(silver, min_support=min_sup, min_confidence=min_conf)
                    st.session_state['assoc_rules'] = rules
                    if len(rules) > 0:
                        st.success(f"Found {len(rules)} rules.")
                    else:
                        st.warning("No rules found for these thresholds.")
                except ImportError as e:
                    st.error(f"ImportError: {e}")
                    
    st.divider()
    
    rules_df = st.session_state.get('assoc_rules')
    if rules_df is not None and not rules_df.empty:
        # Filter toggle
        only_churn = st.checkbox("Show only rules where consequent implies Churn=1")
        display_df = rules_df.copy()
        if only_churn:
            display_df = display_df[display_df['consequents'].str.contains('Churn=1', na=False)]
            
        col_r1, col_r2 = st.columns([3, 2])
        
        with col_r1:
            st.markdown(f"#### Rules Table ({len(display_df)} rules)")
            st.dataframe(display_df.style.background_gradient(subset=['lift'], cmap='Greens'), 
                         use_container_width=True, height=450)
            
        with col_r2:
            st.markdown("#### Top 15 by Lift")
            top_lift = display_df.head(15).copy()
            # Truncate antecedent string for plotting
            top_lift['Rule'] = top_lift['antecedents'].str[:30] + " → " + top_lift['consequents']
            top_lift = top_lift.sort_values('lift', ascending=True)
            
            fig_lift = px.bar(
                top_lift, x='lift', y='Rule', orientation='h',
                title="Rule Lift (strength of association)",
                color='lift', color_continuous_scale='Greens'
            )
            fig_lift.update_layout(height=450, showlegend=False)
            st.plotly_chart(fig_lift, use_container_width=True)
