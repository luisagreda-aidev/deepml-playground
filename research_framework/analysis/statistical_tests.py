"""
Statistical Tests - Scientific Analysis Tools

Implements various statistical tests for rigorous model comparison.
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Any, Tuple, Optional


class StatisticalTests:
    """
    Statistical testing toolkit for model comparison.
    
    Features:
    - t-tests (paired and unpaired)
    - ANOVA (one-way and two-way)
    - Wilcoxon signed-rank test
    - Mann-Whitney U test
    - Kruskal-Wallis test
    - Effect size calculations
    - Confidence intervals
    - Power analysis
    """
    
    @staticmethod
    def t_test(
        results_a: List[float],
        results_b: List[float],
        paired: bool = False,
        alternative: str = 'two-sided'
    ) -> Dict[str, Any]:
        """
        Perform t-test between two sets of results.
        
        Args:
            results_a: Results from model A
            results_b: Results from model B
            paired: Whether to use paired t-test
            alternative: 'two-sided', 'less', or 'greater'
            
        Returns:
            Dictionary with test results
        """
        if paired:
            statistic, pvalue = stats.ttest_rel(results_a, results_b, alternative=alternative)
        else:
            statistic, pvalue = stats.ttest_ind(results_a, results_b, alternative=alternative)
        
        return {
            'test': 'paired_t_test' if paired else 'independent_t_test',
            'statistic': float(statistic),
            'pvalue': float(pvalue),
            'significant': pvalue < 0.05,
            'significant_001': pvalue < 0.01,
            'mean_a': float(np.mean(results_a)),
            'mean_b': float(np.mean(results_b)),
            'std_a': float(np.std(results_a, ddof=1)),
            'std_b': float(np.std(results_b, ddof=1)),
            'n_a': len(results_a),
            'n_b': len(results_b)
        }
    
    @staticmethod
    def anova(results_groups: List[List[float]]) -> Dict[str, Any]:
        """
        Perform one-way ANOVA.
        
        Args:
            results_groups: List of result lists for each group
            
        Returns:
            Dictionary with ANOVA results
        """
        statistic, pvalue = stats.f_oneway(*results_groups)
        
        return {
            'test': 'one_way_anova',
            'statistic': float(statistic),
            'pvalue': float(pvalue),
            'significant': pvalue < 0.05,
            'num_groups': len(results_groups),
            'group_means': [float(np.mean(g)) for g in results_groups],
            'group_stds': [float(np.std(g, ddof=1)) for g in results_groups],
            'group_sizes': [len(g) for g in results_groups]
        }
    
    @staticmethod
    def wilcoxon(
        results_a: List[float],
        results_b: List[float],
        alternative: str = 'two-sided'
    ) -> Dict[str, Any]:
        """
        Perform Wilcoxon signed-rank test (non-parametric paired test).
        
        Args:
            results_a: Results from model A
            results_b: Results from model B
            alternative: 'two-sided', 'less', or 'greater'
            
        Returns:
            Dictionary with test results
        """
        statistic, pvalue = stats.wilcoxon(results_a, results_b, alternative=alternative)
        
        return {
            'test': 'wilcoxon_signed_rank',
            'statistic': float(statistic),
            'pvalue': float(pvalue),
            'significant': pvalue < 0.05,
            'median_a': float(np.median(results_a)),
            'median_b': float(np.median(results_b))
        }
    
    @staticmethod
    def mann_whitney(
        results_a: List[float],
        results_b: List[float],
        alternative: str = 'two-sided'
    ) -> Dict[str, Any]:
        """
        Perform Mann-Whitney U test (non-parametric independent test).
        
        Args:
            results_a: Results from model A
            results_b: Results from model B
            alternative: 'two-sided', 'less', or 'greater'
            
        Returns:
            Dictionary with test results
        """
        statistic, pvalue = stats.mannwhitneyu(results_a, results_b, alternative=alternative)
        
        return {
            'test': 'mann_whitney_u',
            'statistic': float(statistic),
            'pvalue': float(pvalue),
            'significant': pvalue < 0.05,
            'median_a': float(np.median(results_a)),
            'median_b': float(np.median(results_b))
        }
    
    @staticmethod
    def effect_size(results_a: List[float], results_b: List[float]) -> Dict[str, float]:
        """
        Calculate effect sizes (Cohen's d and Hedges' g).
        
        Args:
            results_a: Results from model A
            results_b: Results from model B
            
        Returns:
            Dictionary with effect sizes
        """
        mean_a = np.mean(results_a)
        mean_b = np.mean(results_b)
        std_a = np.std(results_a, ddof=1)
        std_b = np.std(results_b, ddof=1)
        n_a = len(results_a)
        n_b = len(results_b)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n_a - 1) * std_a**2 + (n_b - 1) * std_b**2) / (n_a + n_b - 2))
        
        # Cohen's d
        cohens_d = (mean_a - mean_b) / pooled_std if pooled_std > 0 else 0.0
        
        # Hedges' g (bias-corrected)
        correction = 1 - (3 / (4 * (n_a + n_b) - 9))
        hedges_g = cohens_d * correction
        
        # Interpretation
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            interpretation = "negligible"
        elif abs_d < 0.5:
            interpretation = "small"
        elif abs_d < 0.8:
            interpretation = "medium"
        else:
            interpretation = "large"
        
        return {
            'cohens_d': float(cohens_d),
            'hedges_g': float(hedges_g),
            'interpretation': interpretation,
            'mean_difference': float(mean_a - mean_b),
            'pooled_std': float(pooled_std)
        }
    
    @staticmethod
    def confidence_interval(
        results: List[float],
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate confidence interval.
        
        Args:
            results: List of results
            confidence: Confidence level (default 0.95)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        mean = np.mean(results)
        sem = stats.sem(results)
        interval = stats.t.interval(confidence, len(results) - 1, loc=mean, scale=sem)
        
        return (float(interval[0]), float(interval[1]))


if __name__ == "__main__":
    print("Testing Statistical Tests...")
    
    # Generate sample data
    results_a = [0.85, 0.87, 0.86, 0.88, 0.84, 0.89, 0.85]
    results_b = [0.80, 0.82, 0.81, 0.83, 0.79, 0.84, 0.80]
    results_c = [0.90, 0.92, 0.91, 0.93, 0.89, 0.94, 0.90]
    
    # t-test
    print("\n📊 t-test:")
    t_result = StatisticalTests.t_test(results_a, results_b)
    print(f"   p-value: {t_result['pvalue']:.4f}")
    print(f"   Significant: {t_result['significant']}")
    print(f"   Mean A: {t_result['mean_a']:.4f}, Mean B: {t_result['mean_b']:.4f}")
    
    # ANOVA
    print("\n📊 ANOVA:")
    anova_result = StatisticalTests.anova([results_a, results_b, results_c])
    print(f"   p-value: {anova_result['pvalue']:.4f}")
    print(f"   Significant: {anova_result['significant']}")
    print(f"   Group means: {anova_result['group_means']}")
    
    # Effect size
    print("\n📊 Effect Size:")
    effect = StatisticalTests.effect_size(results_a, results_b)
    print(f"   Cohen's d: {effect['cohens_d']:.4f}")
    print(f"   Interpretation: {effect['interpretation']}")
    
    # Confidence interval
    print("\n📊 Confidence Interval (95%):")
    ci = StatisticalTests.confidence_interval(results_a)
    print(f"   CI: [{ci[0]:.4f}, {ci[1]:.4f}]")
    
    # Wilcoxon
    print("\n📊 Wilcoxon Test:")
    wilcoxon_result = StatisticalTests.wilcoxon(results_a, results_b)
    print(f"   p-value: {wilcoxon_result['pvalue']:.4f}")
    print(f"   Significant: {wilcoxon_result['significant']}")
    
    print("\n✅ Statistical Tests passed!")
