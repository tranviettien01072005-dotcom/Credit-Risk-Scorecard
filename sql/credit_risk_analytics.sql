-- =============================================================================
-- Credit Risk SQL Analytics (DuckDB)
-- Dataset: FICO HELOC (target_default: 1 = Bad/Default, 0 = Good/Non-Default)
-- Demonstrates: CTEs, JOINs, Window Functions, Risk Segmentation, Bad Capture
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
    ROUND(AVG(target_default), 4) AS portfolio_default_rate,
    SUM(is_no_bureau_record) AS no_bureau_record_cnt,
    ROUND(AVG(is_no_bureau_record), 4) AS no_bureau_record_rate,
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
        AVG(target_default) AS overall_dr
    FROM applicant_bands
),
band_agg AS (
    SELECT
        risk_band,
        COUNT(*) AS applicants,
        SUM(target_default) AS defaults,
        ROUND(AVG(target_default), 4) AS default_rate,
        ROUND(AVG(CASE WHEN NetFractionRevolvingBurden >= 0 THEN NetFractionRevolvingBurden END), 2) AS avg_rev_burden,
        ROUND(AVG(CASE WHEN PercentTradesNeverDelq >= 0 THEN PercentTradesNeverDelq END), 2) AS avg_pct_never_delq
    FROM applicant_bands
    GROUP BY risk_band
)
SELECT
    b.risk_band,
    b.applicants,
    ROUND(100.0 * b.applicants / p.total_n, 2) AS pop_share_pct,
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
        ROUND(AVG(target_default), 4) AS default_rate
    FROM segmented
    GROUP BY util_tier, delq_tier
)
SELECT
    util_tier,
    delq_tier,
    applicants,
    defaults,
    default_rate,
    DENSE_RANK() OVER (ORDER BY default_rate DESC) AS risk_rank,
    ROUND(default_rate - AVG(default_rate) OVER (PARTITION BY util_tier), 4) AS diff_vs_util_avg
FROM tier_summary
WHERE applicants >= 30
ORDER BY default_rate DESC;

-- name: bureau_decile_window_analysis
WITH valid_bureau AS (
    SELECT
        ExternalRiskEstimate,
        NetFractionRevolvingBurden,
        AverageMInFile,
        target_default,
        NTILE(10) OVER (ORDER BY ExternalRiskEstimate ASC) AS bureau_decile
    FROM heloc_credit
    WHERE ExternalRiskEstimate > 0
),
decile_metrics AS (
    SELECT
        bureau_decile,
        COUNT(*) AS n_obs,
        MIN(ExternalRiskEstimate) AS min_ere,
        MAX(ExternalRiskEstimate) AS max_ere,
        SUM(target_default) AS bads,
        ROUND(AVG(target_default), 4) AS bad_rate
    FROM valid_bureau
    GROUP BY bureau_decile
)
SELECT
    bureau_decile,
    n_obs,
    min_ere,
    max_ere,
    bads,
    bad_rate,
    ROUND(bad_rate - LAG(bad_rate) OVER (ORDER BY bureau_decile), 4) AS bad_rate_step_change,
    ROUND(
        100.0 * SUM(bads) OVER (ORDER BY bureau_decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / SUM(bads) OVER (),
        2
    ) AS cum_bad_capture_pct
FROM decile_metrics
ORDER BY bureau_decile;
