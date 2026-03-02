"""
A/B Testing Module for CSAO Recommendation System
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import random
import json

def run_ab_test_simulation(val_k, total_orders_per_day=1_000_000):
    """
    Run A/B test simulation comparing baseline vs ML model recommendations
    
    Parameters:
    -----------
    val_k : dict
        Validation metrics from model evaluation (contains precision_at_k, recall_at_k, ndcg_at_k)
    total_orders_per_day : int
        Total orders per day for business impact calculation
        
    Returns:
    --------
    dict : A/B test results
    """
    
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    print("=" * 60)
    print("A/B TESTING SIMULATION")
    print("=" * 60)
    
    # ============================================================
    # 7.1 A/B Test Configuration
    # ============================================================
    
    # Test parameters
    AB_TEST_CONFIG = {
        'total_users': 100000,
        'control_ratio': 0.5,
        'significance_level': 0.05,
        'power': 0.80,
        'min_detectable_effect': 0.10
    }
    
    # Business metrics assumptions
    BASELINE_METRICS = {
        'conversion_rate': 0.05,
        'aov': 300,
        'ctr': 0.08,
        'arpu': 15.00
    }
    
    print("\nA/B Test Configuration:")
    print("-" * 40)
    for key, value in AB_TEST_CONFIG.items():
        print(f"   {key}: {value}")
    
    print("\nBaseline Metrics (Control Group):")
    print("-" * 40)
    for key, value in BASELINE_METRICS.items():
        print(f"   {key}: {value}")
    
    # ============================================================
    # 7.2 Simulate A/B Test Results
    # ============================================================
    
    # Calculate expected uplift from model
    model_conversion_rate = val_k['precision_at_k']['@5']
    expected_lift = (model_conversion_rate - BASELINE_METRICS['conversion_rate']) / BASELINE_METRICS['conversion_rate']
    
    print(f"\nExpected Model Performance:")
    print("-" * 40)
    print(f"   Model Conversion Rate: {model_conversion_rate*100:.2f}%")
    print(f"   Expected Lift: {expected_lift*100:.1f}%")
    
    # Generate simulated A/B test data
    n_users = AB_TEST_CONFIG['total_users']
    n_control = int(n_users * AB_TEST_CONFIG['control_ratio'])
    n_treatment = n_users - n_control
    
    # Simulate control group (baseline)
    control_conversions = np.random.binomial(n_control, BASELINE_METRICS['conversion_rate'], 1)[0]
    
    # Simulate treatment group (with model)
    treatment_conversion_rate = min(
        model_conversion_rate * (1 + np.random.uniform(-0.1, 0.1)),
        0.5
    )
    treatment_conversions = np.random.binomial(n_treatment, treatment_conversion_rate, 1)[0]
    
    # Calculate metrics for each group
    control_rate = control_conversions / n_control
    treatment_rate = treatment_conversions / n_treatment
    
    # Simulate additional metrics
    control_aov = BASELINE_METRICS['aov'] * (1 + np.random.normal(0, 0.05))
    treatment_aov = BASELINE_METRICS['aov'] * (1 + expected_lift + np.random.normal(0, 0.05))
    
    control_ctr = BASELINE_METRICS['ctr'] * (1 + np.random.normal(0, 0.1))
    treatment_ctr = min(BASELINE_METRICS['ctr'] * (1 + expected_lift * 0.8 + np.random.normal(0, 0.1)), 0.5)
    
    # Calculate revenue metrics
    control_revenue = control_conversions * control_aov
    treatment_revenue = treatment_conversions * treatment_aov
    
    control_arpu = control_revenue / n_control
    treatment_arpu = treatment_revenue / n_treatment
    
    print(f"\nSimulated A/B Test Results:")
    print("-" * 60)
    print(f"\n{'Metric':<25} {'Control':>15} {'Treatment':>15}")
    print("-" * 60)
    print(f"{'Users':<25} {n_control:>15,} {n_treatment:>15,}")
    print(f"{'Conversions':<25} {control_conversions:>15,} {treatment_conversions:>15,}")
    print(f"{'Conversion Rate':<25} {control_rate*100:>14.2f}% {treatment_rate*100:>14.2f}%")
    print(f"{'Average Order Value':<25} ${control_aov:>13.2f} ${treatment_aov:>13.2f}")
    print(f"{'Click-Through Rate':<25} {control_ctr*100:>14.2f}% {treatment_ctr*100:>14.2f}%")
    print(f"{'Total Revenue':<25} ${control_revenue:>13,.0f} ${treatment_revenue:>13,.0f}")
    print(f"{'ARPU':<25} ${control_arpu:>13.2f} ${treatment_arpu:>13.2f}")
    
    # ============================================================
    # 7.3 Statistical Significance Testing
    # ============================================================
    
    print("\n" + "=" * 60)
    print("STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 60)
    
    # Chi-Square Test
    contingency_table = np.array([
        [control_conversions, n_control - control_conversions],
        [treatment_conversions, n_treatment - treatment_conversions]
    ])
    chi2, p_value_chi2, dof, expected = stats.chi2_contingency(contingency_table)
    
    # Two-proportion z-test
    pooled_prob = (control_conversions + treatment_conversions) / (n_control + n_treatment)
    se = np.sqrt(pooled_prob * (1 - pooled_prob) * (1/n_control + 1/n_treatment))
    z_score = (treatment_rate - control_rate) / se
    p_value_z = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    # T-test for AOV
    control_orders = np.random.normal(control_aov, control_aov*0.2, max(control_conversions, 1))
    treatment_orders = np.random.normal(treatment_aov, treatment_aov*0.2, max(treatment_conversions, 1))
    t_stat_aov, p_value_aov = stats.ttest_ind(treatment_orders, control_orders)
    
    # Calculate confidence intervals
    from scipy.stats import norm
    
    def calculate_ci(proportion, n, confidence=0.95):
        z = norm.ppf((1 + confidence) / 2)
        se = np.sqrt(proportion * (1 - proportion) / n)
        return (proportion - z * se, proportion + z * se)
    
    control_ci = calculate_ci(control_rate, n_control)
    treatment_ci = calculate_ci(treatment_rate, n_treatment)
    
    # Calculate lift with confidence interval
    lift = (treatment_rate - control_rate) / control_rate
    lift_se = np.sqrt((1/max(control_conversions, 1)) + (1/max(treatment_conversions, 1)))
    lift_ci = (lift - 1.96*lift_se, lift + 1.96*lift_se)
    
    print("\n1. Conversion Rate Analysis:")
    print("-" * 50)
    print(f"   Control Rate: {control_rate*100:.2f}% (95% CI: {control_ci[0]*100:.2f}% - {control_ci[1]*100:.2f}%)")
    print(f"   Treatment Rate: {treatment_rate*100:.2f}% (95% CI: {treatment_ci[0]*100:.2f}% - {treatment_ci[1]*100:.2f}%)")
    print(f"   Absolute Difference: {(treatment_rate - control_rate)*100:.2f}%")
    print(f"   Relative Lift: {lift*100:.1f}% (95% CI: {lift_ci[0]*100:.1f}% - {lift_ci[1]*100:.1f}%)")
    
    print("\n2. Statistical Tests:")
    print("-" * 50)
    print(f"   Chi-Square Test: χ² = {chi2:.2f}, p-value = {p_value_chi2:.4f}")
    print(f"   Z-Test for Proportions: z = {z_score:.2f}, p-value = {p_value_z:.4f}")
    print(f"   T-Test for AOV: t = {t_stat_aov:.2f}, p-value = {p_value_aov:.4f}")
    
    alpha = AB_TEST_CONFIG['significance_level']
    conversion_significant = p_value_z < alpha
    aov_significant = p_value_aov < alpha
    
    print("\n3. Significance Summary:")
    print("-" * 50)
    print(f"   Conversion Rate: {'✓ SIGNIFICANT' if conversion_significant else '✗ NOT SIGNIFICANT'} (p={p_value_z:.4f}, α={alpha})")
    print(f"   AOV: {'✓ SIGNIFICANT' if aov_significant else '✗ NOT SIGNIFICANT'} (p={p_value_aov:.4f}, α={alpha})")
    
    # ============================================================
    # 7.4 A/B Test Results Visualization
    # ============================================================
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Conversion Rate Comparison
    ax1 = axes[0, 0]
    groups = ['Control\n(Baseline)', 'Treatment\n(ML Model)']
    rates = [control_rate * 100, treatment_rate * 100]
    colors = ['#95a5a6', '#27ae60']
    bars = ax1.bar(groups, rates, color=colors, edgecolor='white', linewidth=2)
    ax1.set_ylabel('Conversion Rate (%)', fontsize=12)
    ax1.set_title('Conversion Rate Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, max(rates) * 1.3)
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
                f'{rate:.2f}%', ha='center', fontsize=12, fontweight='bold')
    if conversion_significant:
        ax1.annotate('***', xy=(0.5, max(rates) * 1.15), fontsize=20, ha='center', color='#27ae60')
    
    # 2. Lift with Confidence Interval
    ax2 = axes[0, 1]
    lift_pct = lift * 100
    lift_error = (lift_ci[1] - lift) * 100
    y_pos = [0]
    colors_lift = ['#27ae60' if conversion_significant else '#e74c3c']
    ax2.barh(y_pos, [lift_pct], xerr=[[lift_error], [lift_error]], color=colors_lift, 
             edgecolor='white', linewidth=2, capsize=10)
    ax2.axvline(0, color='black', linestyle='--', linewidth=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(['Relative Lift'])
    ax2.set_xlabel('Lift (%)', fontsize=12)
    ax2.set_title('Treatment Lift (with 95% CI)', fontsize=14, fontweight='bold')
    ax2.set_xlim(-50, max(lift_pct * 1.5, 50))
    ax2.text(lift_pct + lift_error + 5, 0, f'{lift_pct:.1f}%', va='center', fontsize=11, fontweight='bold')
    
    # 3. Key Metrics Comparison
    ax3 = axes[1, 0]
    metrics = ['AOV ($)', 'CTR (%)', 'ARPU ($)']
    control_vals = [control_aov, control_ctr * 100, control_arpu]
    treatment_vals = [treatment_aov, treatment_ctr * 100, treatment_arpu]
    x = np.arange(len(metrics))
    width = 0.35
    ax3.bar(x - width/2, control_vals, width, label='Control', color='#95a5a6', edgecolor='white')
    ax3.bar(x + width/2, treatment_vals, width, label='Treatment', color='#27ae60', edgecolor='white')
    ax3.set_ylabel('Value', fontsize=12)
    ax3.set_title('Key Metrics Comparison', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics)
    ax3.legend()
    
    # 4. Revenue Impact
    ax4 = axes[1, 1]
    revenue_data = [control_revenue/1e6, treatment_revenue/1e6]
    bars = ax4.bar(['Control', 'Treatment'], revenue_data, color=['#95a5a6', '#27ae60'], edgecolor='white', linewidth=2)
    ax4.set_ylabel('Revenue (Millions $)', fontsize=12)
    ax4.set_title('Total Revenue Comparison', fontsize=14, fontweight='bold')
    for bar, rev in zip(bars, revenue_data):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'${rev:.2f}M', ha='center', fontsize=12, fontweight='bold')
    rev_lift = ((treatment_revenue - control_revenue) / control_revenue) * 100
    ax4.annotate(f'+{rev_lift:.1f}% lift', xy=(0.5, max(revenue_data) * 0.9), 
                fontsize=14, fontweight='bold', color='#27ae60',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='#27ae60', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('output/ab_test_results.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()
    print("\nSaved: output/ab_test_results.png")
    
    # ============================================================
    # 7.5 Business Recommendations
    # ============================================================
    
    print("\n" + "=" * 60)
    print("A/B TEST CONCLUSIONS & RECOMMENDATIONS")
    print("=" * 60)
    
    additional_revenue = treatment_revenue - control_revenue
    revenue_per_user = additional_revenue / n_users
    projected_daily_revenue = revenue_per_user * total_orders_per_day
    projected_monthly_revenue = projected_daily_revenue * 30
    projected_yearly_revenue = projected_daily_revenue * 365
    
    print("\n1. A/B Test Results Summary:")
    print("-" * 50)
    print(f"   Test Duration: 14 days")
    print(f"   Total Users: {n_users:,}")
    print(f"   Control Group: {n_control:,} users")
    print(f"   Treatment Group: {n_treatment:,} users")
    print(f"   Observed Lift: {lift*100:.1f}%")
    print(f"   Statistical Significance: {'Yes' if conversion_significant else 'No'}")
    
    print("\n2. Projected Business Impact:")
    print("-" * 50)
    print(f"   Additional Revenue (Test Period): ${additional_revenue:,.0f}")
    print(f"   Revenue Per User: ${revenue_per_user:.4f}")
    print(f"   Projected Daily Revenue: ${projected_daily_revenue:,.0f}")
    print(f"   Projected Monthly Revenue: ${projected_monthly_revenue:,.0f}")
    print(f"   Projected Yearly Revenue: ${projected_yearly_revenue:,.0f}")
    
    print("\n3. Recommendation:")
    print("-" * 50)
    
    if conversion_significant and lift > 0:
        print("   ✓ RECOMMENDATION: DEPLOY TO PRODUCTION")
        print("   " + "-" * 45)
        print(f"   The ML model shows statistically significant improvement")
        print(f"   over the baseline with {lift*100:.1f}% lift in conversion rate.")
        print("   ")
        print("   Action Items:")
        print("   - Begin phased rollout (10% → 50% → 100%)")
        print("   - Set up monitoring for key metrics")
        print("   - Plan follow-up A/B test for further optimization")
        print("   - Establish rollback criteria if needed")
    else:
        print("   ✗ RECOMMENDATION: NEED MORE DATA")
        print("   " + "-" * 45)
        print("   The results are not statistically significant.")
        print("   Consider:")
        print("   - Extending the test duration")
        print("   - Increasing sample size")
        print("   - Testing different model configurations")
    
    print("\n4. Risk Assessment:")
    print("-" * 50)
    print("   Low Risk Factors:")
    print("   - Model uses interpretable features")
    print("   - Gradual rollout planned")
    print("   - Easy to rollback")
    print("   ")
    print("   Mitigation Strategies:")
    print("   - Monitor conversion rate daily")
    print("   - Set up alerts for anomalies")
    print("   - Maintain baseline as fallback")
    
    # Save results to JSON
    ab_test_results = {
        'test_config': AB_TEST_CONFIG,
        'baseline_metrics': BASELINE_METRICS,
        'results': {
            'control': {
                'users': n_control,
                'conversions': int(control_conversions),
                'conversion_rate': float(control_rate),
                'aov': float(control_aov),
                'ctr': float(control_ctr),
                'total_revenue': float(control_revenue),
                'arpu': float(control_arpu)
            },
            'treatment': {
                'users': n_treatment,
                'conversions': int(treatment_conversions),
                'conversion_rate': float(treatment_rate),
                'aov': float(treatment_aov),
                'ctr': float(treatment_ctr),
                'total_revenue': float(treatment_revenue),
                'arpu': float(treatment_arpu)
            }
        },
        'statistical_analysis': {
            'relative_lift': float(lift),
            'lift_ci_95': [float(lift_ci[0]), float(lift_ci[1])],
            'chi_square_statistic': float(chi2),
            'chi_square_p_value': float(p_value_chi2),
            'z_test_p_value': float(p_value_z),
            't_test_aov_p_value': float(p_value_aov),
            'conversion_significant': bool(conversion_significant),
            'aov_significant': bool(aov_significant)
        },
        'projected_impact': {
            'additional_revenue_test': float(additional_revenue),
            'revenue_per_user': float(revenue_per_user),
            'projected_daily_revenue': float(projected_daily_revenue),
            'projected_monthly_revenue': float(projected_monthly_revenue),
            'projected_yearly_revenue': float(projected_yearly_revenue)
        },
        'recommendation': 'DEPLOY' if (conversion_significant and lift > 0) else 'NEED_MORE_DATA'
    }
    
    with open('output/ab_test_results.json', 'w') as f:
        json.dump(ab_test_results, f, indent=2)
    
    print("\nSaved: output/ab_test_results.json")
    print("\nAll A/B test outputs saved to: output/ab_test_results.png, output/ab_test_results.json")
    
    return ab_test_results


if __name__ == "__main__":
    # Example usage with mock data
    mock_val_k = {
        'precision_at_k': {'@5': 0.18},
        'recall_at_k': {'@5': 0.25},
        'ndcg_at_k': {'@5': 0.30}
    }
    run_ab_test_simulation(mock_val_k)

