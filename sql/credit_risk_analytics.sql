-- =============================================================================
-- Credit Risk SQL Analytics (DuckDB)
-- Dataset: FICO HELOC (target_default: 1 = Bad/Default, 0 = Good/Non-Default)
-- Demonstrates: CTEs, JOINs, Weighted Window Functions, Tie-Safe Banding,
--               Portfolio Segmentation, Bad Capture & Risk-Grade Strategy.
-- Note: FICO HELOC has no application date or monthly performance history,
--       so Vintage, Roll Rate, and DPD analyses are intentionally omitted.
-- =============================================================================

-- name: portfolio_overview
WITH base AS (
    SELECT
        *,
        CASE WHEN ExternalRiskEstimate = -9 THEN 1 ELSE 0 END AS is_no_bureau_record
    FROM heloc_credit
)
SELECT
    COUNT(*) AS total_applicants,
    SUM(target_default) AS total_defaults,
    ROUND(1.0 * SUM(target_default) / NULLIF(COUNT(*), 0), 4) AS portfolio_default_rate,
    SUM(is_no_bureau_record) AS no_bureau_record_cnt,
    ROUND(1.0 * SUM(is_no_bureau_record) / NULLIF(COUNT(*), 0), 4) AS no_bureau_record_rate,
    ROUND(AVG(CASE WHEN ExternalRiskEstimate > 0 THEN ExternalRiskEstimate END), 2) AS avg_valid_ext_risk,
    ROUND(AVG(CASE WHEN NetFractionRevolvingBurden >= 0 THEN NetFractionRevolvingBurden END), 2) AS avg_valid_rev_burden
FROM base;

-- name: risk_band_segmentation
WITH applicant_bands AS (
    SELECT
        target_default,
        ExternalRiskEstimate,
        NetFractionRevolvingBurden,
        PercentTradesNeverDelq,
        CASE
            WHEN ExternalRiskEstimate = -9 THEN '0_NoBureauRecord (-9)'
            WHEN ExternalRiskEstimate < 60 THEN '1_VeryHighRisk (<60)'
            WHEN ExternalRiskEstimate < 70 THEN '2_HighRisk (60-69)'
            WHEN ExternalRiskEstimate < 78 THEN '3_MediumRisk (70-77)'
            WHEN ExternalRiskEstimate < 85 THEN '4_LowRisk (78-84)'
            ELSE '5_Prime (85+)'
        END AS risk_band
    FROM heloc_credit
),
portfolio_stats AS (
    SELECT
        COUNT(*) AS total_n,
        SUM(target_default) AS total_bads,
        1.0 * SUM(target_default) / NULLIF(COUNT(*), 0) AS overall_dr
    FROM applicant_bands
),
band_agg AS (
    SELECT
        risk_band,
        COUNT(*) AS applicants,
        SUM(target_default) AS defaults,
        ROUND(1.0 * SUM(target_default) / NULLIF(COUNT(*), 0), 4) AS default_rate,
        ROUND(AVG(CASE WHEN NetFractionRevolvingBurden >= 0 THEN NetFractionRevolvingBurden END), 2) AS avg_rev_burden,
        ROUND(AVG(CASE WHEN PercentTradesNeverDelq >= 0 THEN PercentTradesNeverDelq END), 2) AS avg_pct_never_delq
    FROM applicant_bands
    GROUP BY risk_band
)
SELECT
    b.risk_band,
    b.applicants,
    ROUND(100.0 * b.applicants / NULLIF(p.total_n, 0), 2) AS pop_share_pct,
    b.defaults,
    b.default_rate,
    ROUND(b.default_rate / NULLIF(p.overall_dr, 0), 3) AS relative_risk_lift,
    ROUND(
        100.0 * SUM(b.defaults) OVER (ORDER BY b.risk_band ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / NULLIF(p.total_bads, 0),
        2
    ) AS cum_bad_capture_pct,
    b.avg_rev_burden,
    b.avg_pct_never_delq
FROM band_agg b
CROSS JOIN portfolio_stats p
ORDER BY b.risk_band;

-- name: utilization_x_delinquency_matrix
-- Uses applicant-weighted bad rate per utilization tier (NOT unweighted mean of cell rates)
WITH segmented AS (
    SELECT
        target_default,
        CASE
            WHEN NetFractionRevolvingBurden < 0 THEN 'Special/NA'
            WHEN NetFractionRevolvingBurden < 30 THEN 'Low (<30%)'
            WHEN NetFractionRevolvingBurden < 60 THEN 'Moderate (30-59%)'
            ELSE 'High (60%+)'
        END AS util_tier,
        CASE
            WHEN PercentTradesNeverDelq < 0 THEN 'Special/NA'
            WHEN PercentTradesNeverDelq = 100 THEN 'Clean (100%)'
            WHEN PercentTradesNeverDelq >= 85 THEN 'Minor Delq (85-99%)'
            ELSE 'Severe Delq (<85%)'
        END AS delq_tier
    FROM heloc_credit
),
tier_summary AS (
    SELECT
        util_tier,
        delq_tier,
        COUNT(*) AS applicants,
        SUM(target_default) AS defaults,
        ROUND(1.0 * SUM(target_default) / NULLIF(COUNT(*), 0), 4) AS default_rate
    FROM segmented
    GROUP BY util_tier, delq_tier
),
weighted_tiers AS (
    SELECT
        util_tier,
        delq_tier,
        applicants,
        defaults,
        default_rate,
        ROUND(
            1.0 * SUM(defaults) OVER (PARTITION BY util_tier)
            / NULLIF(SUM(applicants) OVER (PARTITION BY util_tier), 0),
            4
        ) AS util_tier_weighted_dr
    FROM tier_summary
)
SELECT
    util_tier,
    delq_tier,
    applicants,
    defaults,
    default_rate,
    util_tier_weighted_dr,
    ROUND(default_rate - util_tier_weighted_dr, 4) AS diff_vs_util_weighted_avg,
    DENSE_RANK() OVER (ORDER BY default_rate DESC) AS risk_rank
FROM weighted_tiers
WHERE applicants >= 30
ORDER BY default_rate DESC, util_tier, delq_tier;

-- name: bureau_tier_monotonicity_analysis
-- Tie-safe non-overlapping ExternalRiskEstimate buckets (avoids NTILE splitting tied integer scores)
WITH valid_bureau AS (
    SELECT
        ExternalRiskEstimate,
        target_default,
        CASE
            WHEN ExternalRiskEstimate <= 55 THEN 1
            WHEN ExternalRiskEstimate <= 60 THEN 2
            WHEN ExternalRiskEstimate <= 65 THEN 3
            WHEN ExternalRiskEstimate <= 70 THEN 4
            WHEN ExternalRiskEstimate <= 75 THEN 5
            WHEN ExternalRiskEstimate <= 80 THEN 6
            WHEN ExternalRiskEstimate <= 85 THEN 7
            ELSE 8
        END AS bureau_tier
    FROM heloc_credit
    WHERE ExternalRiskEstimate > 0
),
tier_metrics AS (
    SELECT
        bureau_tier,
        COUNT(*) AS n_obs,
        MIN(ExternalRiskEstimate) AS min_ere,
        MAX(ExternalRiskEstimate) AS max_ere,
        SUM(target_default) AS bads,
        ROUND(1.0 * SUM(target_default) / NULLIF(COUNT(*), 0), 4) AS bad_rate
    FROM valid_bureau
    GROUP BY bureau_tier
)
SELECT
    bureau_tier,
    n_obs,
    min_ere,
    max_ere,
    bads,
    bad_rate,
    ROUND(bad_rate - LAG(bad_rate) OVER (ORDER BY bureau_tier), 4) AS bad_rate_step_change,
    ROUND(
        100.0 * SUM(bads) OVER (ORDER BY bureau_tier ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / NULLIF(SUM(bads) OVER (), 0),
        2
    ) AS cum_bad_capture_pct
FROM tier_metrics
ORDER BY bureau_tier;

-- name: bureau_approval_cutoff_strategy
-- Evaluates cumulative approval rate, approved bad rate, and rejected bad capture by ExternalRiskEstimate floor
WITH valid_bureau AS (
    SELECT ExternalRiskEstimate, target_default
    FROM heloc_credit
    WHERE ExternalRiskEstimate > 0
),
cutoffs(ere_cutoff) AS (
    VALUES (60), (65), (70), (75), (80), (85)
),
totals AS (
    SELECT COUNT(*) AS n_total, SUM(target_default) AS total_bads FROM valid_bureau
)
SELECT
    c.ere_cutoff,
    SUM(CASE WHEN v.ExternalRiskEstimate >= c.ere_cutoff THEN 1 ELSE 0 END) AS approved_cnt,
    ROUND(1.0 * SUM(CASE WHEN v.ExternalRiskEstimate >= c.ere_cutoff THEN 1 ELSE 0 END) / NULLIF(MAX(t.n_total), 0), 4) AS approval_rate,
    ROUND(
        1.0 * SUM(CASE WHEN v.ExternalRiskEstimate >= c.ere_cutoff THEN v.target_default ELSE 0 END)
        / NULLIF(SUM(CASE WHEN v.ExternalRiskEstimate >= c.ere_cutoff THEN 1 ELSE 0 END), 0),
        4
    ) AS approved_bad_rate,
    ROUND(
        1.0 * SUM(CASE WHEN v.ExternalRiskEstimate < c.ere_cutoff THEN v.target_default ELSE 0 END)
        / NULLIF(MAX(t.total_bads), 0),
        4
    ) AS rejected_bad_capture
FROM cutoffs c
CROSS JOIN valid_bureau v
CROSS JOIN totals t
GROUP BY c.ere_cutoff
ORDER BY c.ere_cutoff;
