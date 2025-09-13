import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats.mstats import winsorize

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Home Credit Risk Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DATA LOADING AND ADVANCED PREPROCESSING ---
@st.cache_data
def load_and_preprocess_data(file_path):
    """
    Loads, preprocesses, and enriches the application_train.csv data.
    This includes outlier handling and rare category grouping.
    """
    df = pd.read_csv(file_path)
    
    # --- Feature Engineering ---
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365.25
    df['DAYS_EMPLOYED'].replace({365243: np.nan}, inplace=True)
    df['EMPLOYMENT_YEARS'] = -df['DAYS_EMPLOYED'] / 365.25
    
    # Financial Ratios
    df['DTI'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL'].replace(0, np.nan)
    df['LOAN_TO_INCOME'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL'].replace(0, np.nan)
    df['ANNUITY_TO_CREDIT'] = df['AMT_ANNUITY'] / df['AMT_CREDIT'].replace(0, np.nan)
    
    # --- Outlier Handling (Winsorizing) ---
    # Cap extreme values at the 1st and 99th percentiles to reduce skew
    for col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'EMPLOYMENT_YEARS']:
        df[col] = winsorize(df[col].fillna(df[col].median()), limits=[0.01, 0.01])

    # --- Missing Value Imputation ---
    for col in ['EMPLOYMENT_YEARS', 'AMT_ANNUITY', 'AMT_GOODS_PRICE', 'CNT_FAM_MEMBERS']:
        df[col].fillna(df[col].median(), inplace=True)
    for col in ['DTI', 'LOAN_TO_INCOME', 'ANNUITY_TO_CREDIT']:
         df[col].fillna(df[col].median(), inplace=True)
    df['OCCUPATION_TYPE'].fillna(df['OCCUPATION_TYPE'].mode()[0], inplace=True)

    # --- Rare Category Handling ---
    # Group categories with less than 1% representation into 'Other'
    for col in ['NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE']:
        counts = df[col].value_counts(normalize=True)
        rare_labels = counts[counts < 0.01].index
        df[col] = df[col].replace(rare_labels, 'Other')
        
    # Define income brackets after cleaning income
    df['INCOME_BRACKET'] = pd.qcut(df['AMT_INCOME_TOTAL'], q=[0, 0.25, 0.75, 1.0], labels=['Low', 'Mid', 'High'])
    
    return df

try:
    data = load_and_preprocess_data(r'D:\Home Credit EDA\data\application_train.csv')
except FileNotFoundError:
    st.error("Error: 'application_train.csv' not found. Please place the data file in the same directory as 'app.py'.")
    st.stop()

# --- HELPER FUNCTION FOR DOWNLOAD ---
@st.cache_data
def to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

# --- SIDEBAR AND GLOBAL FILTERS ---
st.sidebar.title("Credit Risk Dashboard")
st.sidebar.image("https://images.unsplash.com/photo-1638913662529-1320218c14d6?q=80&w=2070&auto=format&fit=crop", use_column_width=True)

st.sidebar.header("Navigation")
page = st.sidebar.radio("Select a Page", [
    "Overview & Data Quality",
    "Target & Risk Segmentation",
    "Demographics & Household Profile",
    "Financial Health & Affordability",
    "Correlations & Drivers"
])

st.sidebar.header("Global Filters")

# Initialize session state for filters if they don't exist
if 'selected_gender' not in st.session_state:
    st.session_state.selected_gender = 'All'
    st.session_state.selected_age_range = (int(data['AGE_YEARS'].min()), int(data['AGE_YEARS'].max()))
    st.session_state.selected_income_bracket = 'All'
    st.session_state.selected_education = 'All'
    st.session_state.selected_family = 'All'
    st.session_state.selected_housing = 'All'
    st.session_state.selected_employment_range = (int(data['EMPLOYMENT_YEARS'].min()), int(data['EMPLOYMENT_YEARS'].max()))
    
# Filter Widgets
st.session_state.selected_gender = st.sidebar.selectbox("Gender", ['All'] + list(data['CODE_GENDER'].unique()))
st.session_state.selected_age_range = st.sidebar.slider("Age Range", int(data['AGE_YEARS'].min()), int(data['AGE_YEARS'].max()), st.session_state.selected_age_range)
st.session_state.selected_income_bracket = st.sidebar.selectbox("Income Bracket", ['All'] + list(data['INCOME_BRACKET'].cat.categories))
st.session_state.selected_education = st.sidebar.selectbox("Education Level", ['All'] + list(data['NAME_EDUCATION_TYPE'].unique()))
st.session_state.selected_family = st.sidebar.selectbox("Family Status", ['All'] + list(data['NAME_FAMILY_STATUS'].unique()))
st.session_state.selected_housing = st.sidebar.selectbox("Housing Type", ['All'] + list(data['NAME_HOUSING_TYPE'].unique()))
st.session_state.selected_employment_range = st.sidebar.slider("Employment Years", int(data['EMPLOYMENT_YEARS'].min()), int(data['EMPLOYMENT_YEARS'].max()), st.session_state.selected_employment_range)

# Reset Filters Button
if st.sidebar.button("Reset All Filters"):
    st.session_state.selected_gender = 'All'
    st.session_state.selected_age_range = (int(data['AGE_YEARS'].min()), int(data['AGE_YEARS'].max()))
    st.session_state.selected_income_bracket = 'All'
    st.session_state.selected_education = 'All'
    st.session_state.selected_family = 'All'
    st.session_state.selected_housing = 'All'
    st.session_state.selected_employment_range = (int(data['EMPLOYMENT_YEARS'].min()), int(data['EMPLOYMENT_YEARS'].max()))
    st.rerun()

# Apply filters
filtered_df = data.copy()
if st.session_state.selected_gender != 'All':
    filtered_df = filtered_df[filtered_df['CODE_GENDER'] == st.session_state.selected_gender]
if st.session_state.selected_income_bracket != 'All':
    filtered_df = filtered_df[filtered_df['INCOME_BRACKET'] == st.session_state.selected_income_bracket]
if st.session_state.selected_education != 'All':
    filtered_df = filtered_df[filtered_df['NAME_EDUCATION_TYPE'] == st.session_state.selected_education]
if st.session_state.selected_family != 'All':
    filtered_df = filtered_df[filtered_df['NAME_FAMILY_STATUS'] == st.session_state.selected_family]
if st.session_state.selected_housing != 'All':
    filtered_df = filtered_df[filtered_df['NAME_HOUSING_TYPE'] == st.session_state.selected_housing]
filtered_df = filtered_df[filtered_df['AGE_YEARS'].between(st.session_state.selected_age_range[0], st.session_state.selected_age_range[1])]
filtered_df = filtered_df[filtered_df['EMPLOYMENT_YEARS'].between(st.session_state.selected_employment_range[0], st.session_state.selected_employment_range[1])]

# Download Filtered Data Button
st.sidebar.download_button(
    label="⬇️ Download Filtered Data",
    data=to_csv(filtered_df),
    file_name="filtered_credit_data.csv",
    mime="text/csv",
)

# --- PAGE 1: OVERVIEW & DATA QUALITY ---
def page_overview(df):
    st.header("📘 Overview & Data Quality")
    st.markdown("An introduction to the dataset, data quality assessment, and high-level portfolio risk.")

    kpi_row1 = st.columns(5)
    kpi_row1[0].metric("Total Applicants", f"{df.shape[0]:,}")
    kpi_row1[1].metric("Default Rate", f"{df['TARGET'].mean():.2%}")
    kpi_row1[2].metric("Repaid Rate", f"{(1 - df['TARGET'].mean()):.2%}")
    kpi_row1[3].metric("Total Features", f"{df.shape[1]}")
    kpi_row1[4].metric("Categorical Features", f"{len(df.select_dtypes(include='object').columns)}")
    
    kpi_row2 = st.columns(5)
    kpi_row2[0].metric("Numerical Features", f"{len(df.select_dtypes(include=np.number).columns)}")
    kpi_row2[1].metric("Median Age", f"{df['AGE_YEARS'].median():.1f}")
    kpi_row2[2].metric("Median Income", f"${df['AMT_INCOME_TOTAL'].median():,.0f}")
    kpi_row2[3].metric("Median Credit Amount", f"${df['AMT_CREDIT'].median():,.0f}")
    kpi_row2[4].metric("Avg Employment Years", f"{df['EMPLOYMENT_YEARS'].mean():.1f}")
    
    st.subheader("Distributions & Counts")
    chart_cols = st.columns(3)
    
    target_dist = df['TARGET'].value_counts().reset_index()
    target_dist.columns = ['Status', 'Count']
    target_dist['Status'] = target_dist['Status'].map({0: 'Repaid', 1: 'Default'})
    fig_target = px.pie(target_dist, names='Status', values='Count', title='Loan Repayment Status', hole=0.4)
    chart_cols[0].plotly_chart(fig_target, use_container_width=True, key="p1_pie")

    fig_age = px.histogram(df, x='AGE_YEARS', title='Age Distribution', nbins=50)
    chart_cols[1].plotly_chart(fig_age, use_container_width=True, key="p1_age_hist")

    fig_income = px.histogram(df, x='AMT_INCOME_TOTAL', title='Income Distribution')
    chart_cols[2].plotly_chart(fig_income, use_container_width=True, key="p1_income_hist")

    chart_cols2 = st.columns(2)
    fig_credit_box = px.box(df, y='AMT_CREDIT', title='Credit Amount Box Plot')
    chart_cols2[0].plotly_chart(fig_credit_box, use_container_width=True, key="p1_credit_box")
    
    fig_income_box = px.box(df, y='AMT_INCOME_TOTAL', title='Income Box Plot')
    chart_cols2[1].plotly_chart(fig_income_box, use_container_width=True, key="p1_income_box")

# --- PAGE 2: TARGET & RISK SEGMENTATION ---
def page_risk_segmentation(df):
    st.header("🎯 Target & Risk Segmentation")
    st.markdown("Understanding how default rates vary across key applicant segments.")
    
    kpis = st.columns(5)
    defaults_df = df[df['TARGET'] == 1]
    kpis[0].metric("Total Defaults", f"{len(defaults_df):,}")
    kpis[1].metric("Avg Income (Defaulters)", f"${defaults_df['AMT_INCOME_TOTAL'].mean():,.0f}")
    kpis[2].metric("Avg Credit (Defaulters)", f"${defaults_df['AMT_CREDIT'].mean():,.0f}")
    kpis[3].metric("Avg Age (Defaulters)", f"{defaults_df['AGE_YEARS'].mean():.1f}")
    kpis[4].metric("Avg Employment (Defaulters)", f"{defaults_df['EMPLOYMENT_YEARS'].mean():.1f} yrs")

    st.subheader("Default Rates by Category")
    chart_cols = st.columns(2)

    def plot_default_rate(col_name, title):
        df_grouped = df.groupby(col_name, observed=True)['TARGET'].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(df_grouped, x=col_name, y='TARGET', title=title)
        fig.update_yaxes(title_text='Default Rate', tickformat=".2%")
        return fig

    chart_cols[0].plotly_chart(plot_default_rate('NAME_EDUCATION_TYPE', 'Default Rate by Education'), use_container_width=True, key="p2_edu_bar")
    chart_cols[1].plotly_chart(plot_default_rate('NAME_FAMILY_STATUS', 'Default Rate by Family Status'), use_container_width=True, key="p2_fam_bar")
    chart_cols[0].plotly_chart(plot_default_rate('NAME_HOUSING_TYPE', 'Default Rate by Housing Type'), use_container_width=True, key="p2_house_bar")
    chart_cols[1].plotly_chart(plot_default_rate('INCOME_BRACKET', 'Default Rate by Income Bracket'), use_container_width=True, key="p2_inc_bar")

    st.subheader("Distributions by Target")
    chart_cols2 = st.columns(2)
    fig_income_box = px.box(df, x='TARGET', y='AMT_INCOME_TOTAL', title='Income by Repayment Status')
    chart_cols2[0].plotly_chart(fig_income_box, use_container_width=True, key="p2_income_box")
    fig_age_violin = px.violin(df, x='TARGET', y='AGE_YEARS', box=True, title='Age by Repayment Status')
    chart_cols2[1].plotly_chart(fig_age_violin, use_container_width=True, key="p2_age_violin")

# --- PAGE 3: DEMOGRAPHICS & HOUSEHOLD PROFILE ---
def page_demographics(df):
    st.header("👨‍👩‍👧‍👦 Demographics & Household Profile")
    kpis = st.columns(5)
    kpis[0].metric("Avg Family Size", f"{df['CNT_FAM_MEMBERS'].mean():.2f}")
    kpis[1].metric("% With Children", f"{(df['CNT_CHILDREN'] > 0).mean():.1%}")
    kpis[2].metric("% Married", f"{(df['NAME_FAMILY_STATUS'] == 'Married').mean():.1%}")
    kpis[3].metric("% Home Owners", f"{(df['FLAG_OWN_REALTY'] == 'Y').mean():.1%}")
    if not df[df['TARGET']==1].empty:
        kpis[4].metric("Avg Age (Defaulters)", f"{df[df['TARGET']==1]['AGE_YEARS'].mean():.1f}")
    else:
        kpis[4].metric("Avg Age (Defaulters)", "N/A")


    chart_cols = st.columns(2)
    occ_dist = df['OCCUPATION_TYPE'].value_counts().reset_index()
    occ_dist.columns = ['Occupation', 'Count']
    fig_occ = px.bar(occ_dist, x='Occupation', y='Count', title='Applicant Occupations')
    chart_cols[0].plotly_chart(fig_occ, use_container_width=True, key="p3_occ_bar")
    
    children_dist = df['CNT_CHILDREN'].value_counts().reset_index()
    children_dist.columns = ['Num Children', 'Count']
    fig_children = px.bar(children_dist, x='Num Children', y='Count', title='Number of Children')
    chart_cols[1].plotly_chart(fig_children, use_container_width=True, key="p3_children_bar")

    fig_age_target = px.histogram(df, x='AGE_YEARS', color='TARGET', barmode='overlay', title='Age Distribution by Target')
    st.plotly_chart(fig_age_target, use_container_width=True, key="p3_age_target_hist")
    
# --- PAGE 4: FINANCIAL HEALTH & AFFORDABILITY ---
def page_financial_health(df):
    st.header("💰 Financial Health & Affordability")
    kpis = st.columns(5)
    kpis[0].metric("Avg Debt-to-Income (DTI)", f"{df['DTI'].mean():.2%}")
    kpis[1].metric("Avg Loan-to-Income (LTI)", f"{df['LOAN_TO_INCOME'].mean():.2f}")
    kpis[2].metric("Avg Annuity", f"${df['AMT_ANNUITY'].mean():,.0f}")
    kpis[3].metric("Avg Goods Price", f"${df['AMT_GOODS_PRICE'].mean():,.0f}")
    
    df_target_0 = df[df['TARGET']==0]
    df_target_1 = df[df['TARGET']==1]
    
    if not df_target_0.empty and not df_target_1.empty:
        income_gap = df_target_0['AMT_INCOME_TOTAL'].mean() - df_target_1['AMT_INCOME_TOTAL'].mean()
        kpis[4].metric("Income Gap (Non-Def - Def)", f"${income_gap:,.0f}")
    else:
        kpis[4].metric("Income Gap (Non-Def - Def)", "N/A")

    chart_cols = st.columns(2)
    fig_annuity = px.histogram(df, x='AMT_ANNUITY', title='Annuity Distribution')
    chart_cols[0].plotly_chart(fig_annuity, use_container_width=True, key="p4_annuity_hist")
    fig_credit = px.histogram(df, x='AMT_CREDIT', title='Credit Amount Distribution')
    chart_cols[1].plotly_chart(fig_credit, use_container_width=True, key="p4_credit_hist")

    st.markdown("A sample of up to 5,000 points is used for scatter plots for performance.")
    sample_size = min(len(df), 5000)
    
    if sample_size > 0:
        sample_df = df.sample(sample_size, random_state=42)
        scatter_cols = st.columns(2)
        fig_scatter1 = px.scatter(sample_df, x='AMT_INCOME_TOTAL', y='AMT_CREDIT', color='TARGET', opacity=0.5, title='Income vs. Credit')
        scatter_cols[0].plotly_chart(fig_scatter1, use_container_width=True, key="p4_scatter1")
        fig_scatter2 = px.scatter(sample_df, x='AGE_YEARS', y='AMT_CREDIT', color='TARGET', opacity=0.5, title='Age vs. Credit')
        scatter_cols[1].plotly_chart(fig_scatter2, use_container_width=True, key="p4_scatter2")
    else:
        st.warning("Not enough data to display scatter plots for the selected filters.")


# --- PAGE 5: CORRELATIONS & DRIVERS ---
def page_correlations(df):
    st.header("🔗 Correlations & Key Drivers")
    
    if df.shape[0] < 2:
        st.warning("Not enough data to calculate correlations for the selected filters.")
        return

    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr()
    
    if 'TARGET' not in corr_matrix:
        st.warning("TARGET column not available for correlation.")
        return
        
    target_corr = corr_matrix['TARGET'].drop('TARGET').sort_values(ascending=False)
    
    kpis = st.columns(5)
    kpis[0].metric("Top Positive Corr.", f"{target_corr.index[0]} ({target_corr.iloc[0]:.3f})")
    kpis[1].metric("Top Negative Corr.", f"{target_corr.index[-1]} ({target_corr.iloc[-1]:.3f})")
    kpis[2].metric("Corr(Age, Target)", f"{corr_matrix.loc['AGE_YEARS', 'TARGET']:.3f}")
    kpis[3].metric("Corr(Employment, Target)", f"{corr_matrix.loc['EMPLOYMENT_YEARS', 'TARGET']:.3f}")
    kpis[4].metric("Corr(Income, Credit)", f"{corr_matrix.loc['AMT_INCOME_TOTAL', 'AMT_CREDIT']:.3f}")

    st.subheader("Top 20 Features Correlated with Default")
    top_corr = pd.concat([target_corr.head(10), target_corr.tail(10)])
    fig_corr = px.bar(top_corr, x=top_corr.values, y=top_corr.index, orientation='h', title='Features Correlated with Loan Default', color=top_corr.values, color_continuous_scale='RdBu_r')
    fig_corr.update_layout(height=600, coloraxis_showscale=False)
    st.plotly_chart(fig_corr, use_container_width=True, key="p5_corr_bar")

    st.subheader("Correlation Heatmap of Key Variables")
    heatmap_features = ['TARGET', 'AMT_CREDIT', 'AMT_INCOME_TOTAL', 'AMT_ANNUITY', 'AGE_YEARS', 'EMPLOYMENT_YEARS', 'DTI', 'LOAN_TO_INCOME']
    fig_heatmap, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df[heatmap_features].corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, ax=ax)
    st.pyplot(fig_heatmap) # FIXED: Removed the invalid 'key' argument

# --- PAGE ROUTING ---
if page == "Overview & Data Quality":
    page_overview(filtered_df)
elif page == "Target & Risk Segmentation":
    page_risk_segmentation(filtered_df)
elif page == "Demographics & Household Profile":
    page_demographics(filtered_df)
elif page == "Financial Health & Affordability":
    page_financial_health(filtered_df)
elif page == "Correlations & Drivers":
    page_correlations(filtered_df)

# --- FOOTER ---
st.markdown("---")
st.markdown("© 2023 Home Credit Group")