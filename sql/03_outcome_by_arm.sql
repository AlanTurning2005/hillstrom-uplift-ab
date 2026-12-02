SELECT
    segment,
    COUNT(*)::BIGINT AS n,
    SUM(visit)::BIGINT AS visits,
    SUM(conversion)::BIGINT AS conversions,
    AVG(spend)::DOUBLE AS spend_mean,
    VAR_SAMP(spend)::DOUBLE AS spend_var_samp
FROM hillstrom
GROUP BY segment
ORDER BY segment;
