-- Supplier scorecard: on-time and in-full rate, average delay of late deliveries, rank and spend share
WITH d AS (
    SELECT supplier, invoice_vnd,
           JULIANDAY(received) - JULIANDAY(eta) AS days_late,
           received_qty >= ordered_qty          AS in_full
    FROM supplier_deliveries
), s AS (
    SELECT supplier,
           COUNT(*)                                                         AS deliveries,
           ROUND(100.0 * AVG(days_late <= 0), 1)                            AS on_time_pct,
           ROUND(100.0 * AVG(days_late <= 0 AND in_full), 1)                AS otif_pct,
           ROUND(AVG(CASE WHEN days_late > 0 THEN days_late END), 1)        AS avg_days_late,
           SUM(invoice_vnd)                                                 AS spend_vnd
    FROM d
    GROUP BY supplier
)
SELECT supplier, deliveries, on_time_pct, otif_pct, avg_days_late,
       ROUND(100.0 * spend_vnd / SUM(spend_vnd) OVER (), 1) AS spend_share_pct,
       RANK() OVER (ORDER BY otif_pct DESC)                 AS rank_otif
FROM s
ORDER BY rank_otif, supplier;
