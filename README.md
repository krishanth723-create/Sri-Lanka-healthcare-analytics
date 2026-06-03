# 🇱🇰 Sri Lanka Healthcare Insights
> **Data Science Architecture & Macroeconomic Panel Data Ecosystem**

[![Streamlit App](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?style=flat-square&logo=Streamlit&logoColor=white)](https://streamlit.io)
[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An advanced panel data platform evaluating the intersection of **economic metrics, infrastructure investment, and environmental quality** on public health outcomes. The project models Sri Lanka (LKA) against regional South Asian peers: India (IND), Bangladesh (BGD), and Pakistan (PAK).

---

## 🏗️ System Architecture

The ecosystem features a resilient data ingestion pipeline that performs a live health-check handshake with the World Bank database. If the external servers are offline or slow (exceeding a `5-second` timeout), the pipeline seamlessly transitions to a localized synthetic data generation matrix to preserve dashboard interactivity.

```mermaid
graph TD
    %% Styling
    classDef main fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef pipe fill:#efebe9,stroke:#4e342e,stroke-width:2px;
    classDef model fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    classDef ui fill:#fff3e0,stroke:#e65100,stroke-width:2px;

    %% Nodes
    Slider[Sidebar Timeline Slider<br>2000 - 2026]:::main
    Handshake{API Handshake<br>5s Timeout}:::pipe
    WB_API[World Bank Live API]:::pipe
    Mock_Gen[Localized Mock Engine]:::pipe
    Clean[Data Pipeline & Imputation<br>Country-mean Imputer]:::pipe
    Reg[Ordinary Least Squares Regression<br>sklearn LinearRegression]:::model
    Surface[Regression Surface Grid]:::model
    Metrics[Metric Nodes:<br>Samples, R², Vector Weights]:::ui
    Plot3D[Plotly 3D Scatter & Surface Space]:::ui

    %% Connections
    Slider --> Handshake
    Handshake -- Live/Online --> WB_API
    Handshake -- Connection Timeout --> Mock_Gen
    WB_API --> Clean
    Mock_Gen --> Clean
    Clean --> Reg
    Reg --> Surface
    Reg --> Metrics
    Surface --> Plot3D
```

---

## 📊 Analytical Projects & Model Formulary

The application fits three separate multivariate linear regression models mapping specific socio-economic dimensions:

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \epsilon$$

| Project Dimension | Dependent Variable ($Y$) | Independent Variable ($X_1$) | Independent Variable ($X_2$) |
| :--- | :--- | :--- | :--- |
| **👶 1. Economic Stress vs Child Health** | **Infant Mortality Rate**<br>`SP.DYN.IMRT.IN` (per 1,000 live births) | **GDP per Capita**<br>`NY.GDP.PCAP.CD` (current USD) | **Inflation Rate**<br>`FP.CPI.TOTL.ZG` (CPI Annual %) |
| **🏥 2. Infrastructure vs Longevity** | **Life Expectancy at Birth**<br>`SP.DYN.LE00.IN` (Years) | **Health Expenditure**<br>`SH.XPD.CHEX.GD.ZS` (% of GDP) | **Sanitation Access**<br>`SH.STA.SMAN.ZS` (% of Pop) |
| **🫁 3. Urbanization vs Chronic Hazard** | **NCD Mortality %**<br>`SH.DTH.NCOM.ZS` (Total Deaths %) | **Urban Population**<br>`SP.URB.TOTL.IN.ZS` (% of Total) | **PM2.5 Exposure**<br>`EN.ATM.PM25.MC.M3` ($\mu g/m^3$) |

---

## ⚡ Interactive Engine Highlights

* **Hyper-Dimensional Visualization:** Renders interactive 3D scatter plots utilizing **Plotly** to represent historical data points.
* **Regression Geometry:** Evaluates and plots the optimal 3D regression plane showing visual correlations and interaction paths.
* **On-the-Fly Re-training:** When users adjust the timeline range, the underlying model is dynamically retrained on the filtered dataset.
* **Data-Quality Resiliency:** Handles missing records gracefully by grouping variables by country and imputing missing data using regional mean vectors.

---

## 🚀 Installation & Quick Start

### 📦 Dependencies Setup
Make sure you have **Python 3.8+** installed. Install the library dependencies from the package manifest:

```bash
pip install -r requirements.txt
```

### 🖥️ Start Application
Fire up the local Streamlit dashboard engine:

```bash
streamlit run app.py
```

---

## 📁 Repository Map

* **[app.py](file:///c:/Users/DELL/Desktop/srilanka-healthcare-analytics/app.py)** — Contains the Streamlit layout, live/mock data retrieval system, regression model training, and Plotly charting configurations.
* **[requirements.txt](file:///c:/Users/DELL/Desktop/srilanka-healthcare-analytics/requirements.txt)** — Lists the core data science dependencies (`streamlit`, `pandas`, `scikit-learn`, `world_bank_data`, `plotly`, `numpy`).
* **[README.md](file:///c:/Users/DELL/Desktop/srilanka-healthcare-analytics/README.md)** — Project documentation, data specifications, and visual structural map.
