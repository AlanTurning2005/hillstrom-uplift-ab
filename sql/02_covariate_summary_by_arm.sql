SELECT
    segment,
    AVG(recency)::DOUBLE AS recency_mean,
    VAR_SAMP(recency)::DOUBLE AS recency_var_samp,
    AVG(history)::DOUBLE AS history_mean,
    VAR_SAMP(history)::DOUBLE AS history_var_samp,
    AVG(mens)::DOUBLE AS mens,
    AVG(womens)::DOUBLE AS womens,
    AVG(newbie)::DOUBLE AS newbie,
    AVG(CASE WHEN zip_code = 'Rural' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "zip_code=Rural",
    AVG(CASE WHEN zip_code = 'Surburban' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "zip_code=Surburban",
    AVG(CASE WHEN zip_code = 'Urban' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "zip_code=Urban",
    AVG(CASE WHEN channel = 'Multichannel' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "channel=Multichannel",
    AVG(CASE WHEN channel = 'Phone' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "channel=Phone",
    AVG(CASE WHEN channel = 'Web' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "channel=Web",
    AVG(CASE WHEN history_segment = '1) $0 - $100' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=1) $0 - $100",
    AVG(CASE WHEN history_segment = '2) $100 - $200' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=2) $100 - $200",
    AVG(CASE WHEN history_segment = '3) $200 - $350' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=3) $200 - $350",
    AVG(CASE WHEN history_segment = '4) $350 - $500' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=4) $350 - $500",
    AVG(CASE WHEN history_segment = '5) $500 - $750' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=5) $500 - $750",
    AVG(CASE WHEN history_segment = '6) $750 - $1,000' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=6) $750 - $1,000",
    AVG(CASE WHEN history_segment = '7) $1,000 +' THEN 1.0 ELSE 0.0 END)::DOUBLE AS "history_segment=7) $1,000 +"
FROM hillstrom
GROUP BY segment
ORDER BY segment;
