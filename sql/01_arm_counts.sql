SELECT
    segment,
    COUNT(*)::BIGINT AS n,
    COUNT(*)::DOUBLE / SUM(COUNT(*)) OVER () AS share
FROM hillstrom
GROUP BY segment
ORDER BY segment;
