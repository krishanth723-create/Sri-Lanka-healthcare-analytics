import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import world_bank_data as wb
from sklearn.linear_model import LinearRegression
import urllib.request

# 1. Page Configuration & Header
st.set_page_config(page_title="Sri Lanka Healthcare Analytics", layout="wide")
st.title("🇱🇰 Sri Lanka Healthcare Insights: Data Science Architecture")
st.markdown("An advanced macro-level panel data ecosystem evaluating the structural intersections of economy, environment, and public health infrastructure.")

# 2. Universal Data Pipeline with explicit network timeout
@st.cache_data(show_spinner="Connecting to World Bank API Matrix...")
def fetch_lanka_health_data(y_id, x1_id, x2_id, y_name, x1_name, x2_name, years):
    try:
        # Quick 5-second check to see if World Bank servers are online and responsive
        urllib.request.urlopen("https://worldbank.org", timeout=5)
        
        countries = ['LKA', 'IND', 'BGD', 'PAK']
        y_df = wb.get_series(y_id, country=countries, date=years).to_frame(name=y_name)
        x1_df = wb.get_series(x1_id, country=countries, date=years).to_frame(name=x1_name)
        x2_df = wb.get_series(x2_id, country=countries, date=years).to_frame(name=x2_name)

        df = y_df.join(x1_df).join(x2_df).reset_index()
        
        # Clean data by filling gaps with country means
        df[y_name] = df.groupby('country')[y_name].transform(lambda x: x.fillna(x.mean()))
        df[x1_name] = df.groupby('country')[x1_name].transform(lambda x: x.fillna(x.mean()))
        df[x2_name] = df.groupby('country')[x2_name].transform(lambda x: x.fillna(x.mean()))
        df.dropna(inplace=True)
        return df, False
    except Exception as e:
        # Network timed out or failed -> Instantly trigger fallback dataset
        years_list = list(years)
        data_list = []
        for c in ['LKA', 'IND', 'BGD', 'PAK']:
            if "Mortality" in y_name:
                base_y, base_x1, base_x2 = (10.0 if c=='LKA' else 35.0), (3000 if c=='LKA' else 1800), (8.0 if c=='LKA' else 12.0)
            elif "Expectancy" in y_name:
                base_y, base_x1, base_x2 = (76.0 if c=='LKA' else 68.0), (3.8 if c=='LKA' else 3.2), (88.0 if c=='LKA' else 65.0)
            else:
                base_y, base_x1, base_x2 = (21.0 if c=='LKA' else 24.0), (18.5 if c=='LKA' else 32.0), (28.0 if c=='LKA' else 42.0)
                
            for idx, y in enumerate(years_list):
                data_list.append({
                    'country': c, 'year': str(y),
                    y_name: max(1, base_y + (idx * (-0.2 if "Mortality" in y_name else 0.15)) + np.random.normal(0, 0.1)),
                    x1_name: max(1, base_x1 + (idx * (120 if "Capita" in x1_name else 0.03)) + np.random.normal(0, 0.4)),
                    x2_name: max(1, base_x2 + (idx * (0.5 if "Access" in x2_name else 0.2)) + np.random.normal(0, 0.3))
                })
        return pd.DataFrame(data_list), True

# Timeline Settings
# year_limits என்பதை start_year, end_year என இரண்டாகப் பிரிக்கிறோம்
start_year, end_year = st.sidebar.slider("Select Analytical Timeline Matrix:", 2000, 2026, (2005, 2022))
target_years = range(start_year, end_year + 1) 



# Initialize Tabs
tab1, tab2, tab3 = st.tabs([
    "👶 1. Economic Stress & Child Malnutrition", 
    "🏥 2. Infrastructure Investment & Life Expectancy", 
    "🫁 3. Urbanization, Pollution & Chronic Mortality"
])

# ==================================================================
# TAB 1: CHILD MALNUTRITION
# ==================================================================
with tab1:
    st.header("Project 1: Impact of Macroeconomic Shifts on Child Health")
    df1, is_mock1 = fetch_lanka_health_data(
        'SP.DYN.IMRT.IN', 'NY.GDP.PCAP.CD', 'FP.CPI.TOTL.ZG',
        'Infant_Mortality', 'GDP_per_Capita', 'Inflation_Rate', target_years
    )
    if is_mock1: st.caption("⚠️ World Bank API down/lagging. Displaying localized mock pipeline simulation.")
    
    X1 = df1[['GDP_per_Capita', 'Inflation_Rate']]
    Y1 = df1['Infant_Mortality']
    model1 = LinearRegression().fit(X1, Y1)
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Nodes Observed", len(df1))
    c2.metric("Model Strength ($R^2$)", f"{model1.score(X1, Y1):.4f}")
    c3.metric("Inflation Impact Vector (ß2)", f"{model1.coef_[1]:.3f}") # Fixed indexing here
    
    fig1 = go.Figure()
    for country in df1['country'].unique():
        sub = df1[df1['country'] == country]
        fig1.add_trace(go.Scatter3d(x=sub['GDP_per_Capita'], y=sub['Inflation_Rate'], z=sub['Infant_Mortality'], mode='markers', name=str(country)))
        
    x_range = np.linspace(df1['GDP_per_Capita'].min(), df1['GDP_per_Capita'].max(), 10)
    y_range = np.linspace(df1['Inflation_Rate'].min(), df1['Inflation_Rate'].max(), 10)
    X_m, Y_m = np.meshgrid(x_range, y_range)
    Z_m = model1.intercept_ + (model1.coef_[0] * X_m) + (model1.coef_[1] * Y_m)
    fig1.add_trace(go.Surface(x=x_range, y=y_range, z=Z_m, opacity=0.4, colorscale='Blues', showscale=False))
    fig1.update_layout(scene=dict(xaxis_title='GDP per Capita ($)', yaxis_title='Inflation Rate (%)', zaxis_title='Infant Mortality'), height=500, margin=dict(l=0,r=0,b=0,t=0))
    st.plotly_chart(fig1, use_container_width=True)

# ==================================================================
# TAB 2: HEALTHCARE INVESTMENT
# ==================================================================
with tab2:
    st.header("Project 2: Infrastructure Investment vs Life Longevity")
    df2, is_mock2 = fetch_lanka_health_data(
        'SP.DYN.LE00.IN', 'SH.XPD.CHEX.GD.ZS', 'SH.STA.SMAN.ZS',
        'Life_Expectancy', 'Health_Expenditure_GDP', 'Sanitation_Access', target_years
    )
    if is_mock2: st.caption("⚠️ World Bank API down/lagging. Displaying localized mock pipeline simulation.")
    
    X2 = df2[['Health_Expenditure_GDP', 'Sanitation_Access']]
    Y2 = df2['Life_Expectancy']
    model2 = LinearRegression().fit(X2, Y2)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Nodes Observed", len(df2))
    col2.metric("Model Strength ($R^2$)", f"{model2.score(X2, Y2):.4f}")
    col3.metric("Sanitation Drive Vector (ß2)", f"{model2.coef_[1]:.3f}") # Fixed indexing here
    
    fig2 = go.Figure()
    for country in df2['country'].unique():
        sub = df2[df2['country'] == country]
        fig2.add_trace(go.Scatter3d(x=sub['Health_Expenditure_GDP'], y=sub['Sanitation_Access'], z=sub['Life_Expectancy'], mode='markers', name=str(country)))
        
    x_range2 = np.linspace(df2['Health_Expenditure_GDP'].min(), df2['Health_Expenditure_GDP'].max(), 10)
    y_range2 = np.linspace(df2['Sanitation_Access'].min(), df2['Sanitation_Access'].max(), 10)
    X_m2, Y_m2 = np.meshgrid(x_range2, y_range2)
    Z_m2 = model2.intercept_ + (model2.coef_[0] * X_m2) + (model2.coef_[1] * Y_m2)
    fig2.add_trace(go.Surface(x=x_range2, y=y_range2, z=Z_m2, opacity=0.4, colorscale='Greens', showscale=False))
    fig2.update_layout(scene=dict(xaxis_title='Health Exp (% GDP)', yaxis_title='Sanitation Access (%)', zaxis_title='Life Expectancy'), height=500, margin=dict(l=0,r=0,b=0,t=0))
    st.plotly_chart(fig2, use_container_width=True)

# ==================================================================
# TAB 3: CHRONIC NCD MORTALITY
# ==================================================================
with tab3:
    st.header("Project 3: Urban Sprawl, Air Pollution & Chronic Diseases")
    df3, is_mock3 = fetch_lanka_health_data(
        'SH.DTH.NCOM.ZS', 'SP.URB.TOTL.IN.ZS', 'EN.ATM.PM25.MC.M3',
        'NCD_Mortality', 'Urban_Population_Pct', 'PM25_Exposure', target_years
    )
    if is_mock3: st.caption("⚠️ World Bank API down/lagging. Displaying localized mock pipeline simulation.")
    
    X3 = df3[['Urban_Population_Pct', 'PM25_Exposure']]
    Y3 = df3['NCD_Mortality']
    model3 = LinearRegression().fit(X3, Y3)
    
    cols1, cols2, cols3 = st.columns(3)
    cols1.metric("Nodes Observed", len(df3))
    cols2.metric("Model Strength ($R^2$)", f"{model3.score(X3, Y3):.4f}")
    cols3.metric("Pollution Hazard Vector (ß2)", f"{model3.coef_[1]:.3f}") # Fixed indexing here
    
    fig3 = go.Figure()
    for country in df3['country'].unique():
        sub = df3[df3['country'] == country]
        fig3.add_trace(go.Scatter3d(x=sub['Urban_Population_Pct'], y=sub['PM25_Exposure'], z=sub['NCD_Mortality'], mode='markers', name=str(country)))
        
    x_range3 = np.linspace(df3['Urban_Population_Pct'].min(), df3['Urban_Population_Pct'].max(), 10)
    y_range3 = np.linspace(df3['PM25_Exposure'].min(), df3['PM25_Exposure'].max(), 10)
    X_m3, Y_m3 = np.meshgrid(x_range3, y_range3)
    Z_m3 = model3.intercept_ + (model3.coef_[0] * X_m3) + (model3.coef_[1] * Y_m3)
    fig3.add_trace(go.Surface(x=x_range3, y=y_range3, z=Z_m3, opacity=0.4, colorscale='Purples', showscale=False))
    fig3.update_layout(scene=dict(xaxis_title='Urban Pop %', yaxis_title='PM2.5 Exposure', zaxis_title='NCD Mortality %'), height=500, margin=dict(l=0,r=0,b=0,t=0))
    st.plotly_chart(fig3, use_container_width=True)

