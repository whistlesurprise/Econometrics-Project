import numpy as np 
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew
from scipy.stats import jarque_bera
import statsmodels.stats.diagnostic as d
import os
from statsmodels.stats.stattools import durbin_watson
from scipy.stats import norm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def read_data(file_path):
    if 'xlsx' in file_path:  
        return pd.read_excel(file_path)
    else:
        return pd.read_csv(file_path)
    
def clean_process_data(crime_df, inflation_df, gdp_pc_df, ue_df, urbanization_df,gni_df):
    
   
    crime_df = crime_df.rename(columns={
        'flagCode': 'Country Code',
        'country': 'Country'
    })
    
    
    inflation_clean = inflation_df[['Country Code', 2024]].rename(columns={2024: 'Inflation_2024'})
    gdp_clean = gdp_pc_df[['Country Code', '2024']].rename(columns={'2024': 'GDP_Per_Capita_2024'})
    ue_clean = ue_df[['Country Code', 2024]].rename(columns={2024: 'Unemployment_2024'})
    crime_clean = crime_df[['Country Code', 'NumbeoCrimeIndex_2024']].rename(columns={'NumbeoCrimeIndex_2024': 'CrimeIndex_2024'})
    urban_clean = urbanization_df[['Country Code', '2024']].rename(columns={'2024': 'Urbanization_2024'})
    gni_clean = gni_df[['Country Code', '2024']].rename(columns={'2024': 'GNI_Per_Capita_2024'})
    
    
    merged_df = inflation_clean.merge(gdp_clean, on='Country Code', how='inner') \
        .merge(ue_clean, on='Country Code', how='inner') \
        .merge(crime_clean, on='Country Code', how='inner') \
        .merge(urban_clean, on='Country Code', how='inner') \
        .merge(gni_clean, on='Country Code', how='inner')
    
    
    clean_df = merged_df.rename(columns={'Country Code': 'Country_Code'})
    
    
    clean_df = clean_df.drop_duplicates(subset='Country_Code')
    clean_df = clean_df.reset_index(drop=True)
    
    return clean_df

def check_skew(df, variables, titles, filename, nrows=2, ncols=2):
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 10))
    
    for ax, var, title in zip(axes.flatten(), variables, titles):
        skewness = skew(df[var])
        
        
        n, bins, patches = ax.hist(df[var], bins=30, edgecolor='black', alpha=0.7, label='Data')
        
        
        mu = df[var].mean()
        sigma = df[var].std()
        x = np.linspace(df[var].min(), df[var].max(), 100)
        
        
        bin_width = bins[1] - bins[0]
        total_count = len(df[var])
        normal_curve = norm.pdf(x, mu, sigma) * bin_width * total_count
        
        ax.plot(x, normal_curve, 'b-', linewidth=2, label='Normal Curve')
        
        ax.set_xlabel(title)
        ax.set_ylabel('Frequency')
        ax.set_title(f'{title} Distribution (Skew: {skewness:.2f})')
        ax.axvline(mu, color='red', linestyle='--', linewidth=2, label='Mean')
        ax.axvline(df[var].median(), color='green', linestyle='--', linewidth=2, label='Median')
        ax.legend()
        ax.grid(alpha=0.3)
    
    for i in range(len(variables), nrows * ncols):
        axes.flatten()[i].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(os.getcwd(), 'outputs', 'figures', filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {save_path}")
    plt.show()
    
    return fig

def log_transform(df):
    df = df.copy()
    
    
    infl_shifted = df['Inflation_2024'] + abs(df['Inflation_2024'].min()) + 1
    df['Log_Inflation'] = np.log(infl_shifted)
    
    
    ue_shifted = df['Unemployment_2024'] + abs(df['Unemployment_2024'].min()) + 1
    df['Log_Unemployment'] = np.log(ue_shifted)
    
    df['Log_GDP_Per_Capita'] = np.log(np.maximum(df['GDP_Per_Capita_2024'], 1e-6))
    
    return df

def fit_model(df, features, target):
    X = df[features]  
    y = df[target]
    X = sm.add_constant(X)
    
    if 'gni_dummy' in features or 'urban_dummy' in features:
        model = sm.OLS(y, X).fit(cov_type='HC3')
    else:
        model = sm.OLS(y, X).fit()
    
    return model

def plot_ols_results(df, results, features, target, filename):
 
    
    y_actual = results.model.endog
    y_fitted = results.fittedvalues
    residuals = results.resid
    
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14))
    
    
    ax1.scatter(y_fitted, y_actual, alpha=0.5, s=50)
    

    for i in range(len(y_fitted)):
        ax1.text(y_fitted.iloc[i], y_actual[i], df['Country_Code'].iloc[i], 
                 fontsize=7, alpha=0.7)
    

    min_val = min(y_fitted.min(), y_actual.min())
    max_val = max(y_fitted.max(), y_actual.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    ax1.set_xlabel('Fitted Values')
    ax1.set_ylabel('Actual Values')
    ax1.set_title(f'Actual vs Fitted (R² = {results.rsquared:.3f})')
    ax1.grid(True, alpha=0.3)
    

    ax2.scatter(y_fitted, residuals, alpha=0.5, s=50)
    

    for i in range(len(y_fitted)):
        ax2.text(y_fitted.iloc[i], residuals.iloc[i], df['Country_Code'].iloc[i], 
                 fontsize=7, alpha=0.7)
    
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    
    ax2.set_xlabel('Fitted Values')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residuals vs Fitted')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    

    output_dir = 'outputs/figures'
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved to {save_path}")
    
    plt.show()
    return fig

def heteroskadacity_check(model):
    test_result = d.het_breuschpagan(model.resid, model.model.exog)
    
    if test_result[1] < 0.05:
        print(f"Heteroskedasticity exists - p-value is {test_result[1]:.4f}, we reject H0")
    else:
        print(f"Homoskedasticity exists - p-value is {test_result[1]:.4f}, we do not have grounds to reject the null hypothesis")

def autocorrelation_check(model):

    dw_statistic = durbin_watson(model.resid)
    
    if dw_statistic < 1.5:
        print(f"Positive autocorrelation detected - Durbin-Watson statistic: {dw_statistic:.4f} < 1.5")
    elif dw_statistic > 2.5:
        print(f"Negative autocorrelation detected - Durbin-Watson statistic: {dw_statistic:.4f} > 2.5")
    else:
        print(f"No significant autocorrelation - Durbin-Watson statistic: {dw_statistic:.4f} (1.5 ≤ DW ≤ 2.5)")

def normality_of_residuals(model,filename):

    res_fig = sm.qqplot(model.resid, line='s')
    plt.title('Q-Q Plot of Residuals', fontsize=14, fontweight='bold')
    plt.xlabel('Theoretical Quantiles', fontsize=12)
    plt.ylabel('Sample Quantiles', fontsize=12)
    plt.grid(alpha=0.3)
    
    output_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {save_path}")
    plt.show()
    
    return res_fig

def normality_check(model):
    test_result = jarque_bera(model.resid)
    
    if test_result[1] < 0.05:
        print(f"Residuals do not distribute normally - p-value is {test_result[1]:.4f}, we reject H0")
    else:
        print(f"Residuals are distributed normally - p-value is {test_result[1]:.4f}, we do not have grounds to reject the null hypothesis")

def reset_check(model):
    test_result = d.linear_reset(model, power=2, use_f=True)
    
    if test_result.pvalue < 0.05:
        print(f"Model is misspecified - p-value is {test_result.pvalue:.4f}, we reject H0")
    else:
        print(f"Model is correctly specified - p-value is {test_result.pvalue:.4f}, we do not have grounds to reject the null hypothesis")


def check_vif(df, features):
    X = df[features]
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_data

def check_correlation_matrix(df, features, filename):
    corr_matrix = df[features].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', square=True, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix', fontsize=16, fontweight='bold')
    
    output_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {save_path}")
    plt.show()
    
    return corr_matrix

def assign_dummy(row, column, threshold):
    if row[column] >= threshold:
        return 1  
    else:
        return 0  

def define_dummy(df, column, threshold, dummy_name):
    df[dummy_name] = df.apply(lambda row: assign_dummy(row, column, threshold), axis=1)
    return df  
   
def check_leverage_points(model):
    influence = model.get_influence()
    leverage = influence.hat_matrix_diag
    standardized_residuals = influence.resid_studentized_internal
    
    leverage_threshold = 2 * (model.df_model + 1) / model.nobs
    high_leverage_points = np.where(leverage > leverage_threshold)[0]
    
    print(f"Leverage threshold: {leverage_threshold:.4f}")
    print(f"High leverage points (indices): {high_leverage_points}")
    
    return high_leverage_points

def plot_leverage_vs_residuals(model, filename):
    influence = model.get_influence()
    leverage = influence.hat_matrix_diag
    standardized_residuals = influence.resid_studentized_internal
    
    plt.figure(figsize=(10, 6))
    plt.scatter(leverage, standardized_residuals, alpha=0.6)
    
    leverage_threshold = 2 * (model.df_model + 1) / model.nobs
    plt.axvline(x=leverage_threshold, color='r', linestyle='--', label='Leverage Threshold')
    plt.axhline(y=0, color='black', linestyle='-')
    
    plt.xlabel('Leverage')
    plt.ylabel('Standardized Residuals')
    plt.title('Leverage vs. Standardized Residuals')
    plt.legend()
    plt.grid(alpha=0.3)
    
    output_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {save_path}")
    plt.show()

def cooks_distance_analysis(model, filename):
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    
    plt.figure(figsize=(10, 6))
    plt.stem(np.arange(len(cooks_d)), cooks_d, markerfmt=",")
    
    threshold = 4 / model.nobs
    plt.axhline(y=threshold, color='r', linestyle='--', label='Cooks Distance Threshold')
    
    plt.xlabel('Observation Index')
    plt.ylabel("Cook's Distance")
    plt.title("Cook's Distance for Each Observation")
    plt.legend()
    plt.grid(alpha=0.3)
    
    output_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {save_path}")
    plt.show()








    
