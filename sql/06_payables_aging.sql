-- Unpaid supplier invoices on 2025-12-31 by age bucket, with share of the total
WITH o AS (
    SELECT invoice_vnd, JULIANDAY('2025-12-31') - JULIANDAY(due_date) AS overdue
    FROM supplier_deliveries
    WHERE paid_date IS NULL OR paid_date = ''
), b AS (
    SELECT CASE WHEN overdue <= -30 THEN '1 Due later'
                WHEN overdue <= 0   THEN '2 Due in 30 days'
                WHEN overdue <= 30  THEN '3 1-30 days late'
                WHEN overdue <= 60  THEN '4 31-60 days late'
                ELSE                     '5 60+ days late' END AS bucket,
           invoice_vnd
    FROM o
)
SELECT bucket, COUNT(*) AS invoices, SUM(invoice_vnd) AS amount_vnd,
       ROUND(100.0 * SUM(invoice_vnd) / SUM(SUM(invoice_vnd)) OVER (), 1) AS share_pct
FROM b
GROUP BY bucket
ORDER BY bucket;
