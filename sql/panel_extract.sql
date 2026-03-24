SELECT
    CONCAT(s.store_id, '__', s.item_id) AS series_id,
    s.item_id,
    s.dept_id,
    s.cat_id,
    s.store_id,
    s.state_id,
    s.d,
    s.y,
    CAST(c.date AS DATE) AS date,
    c.wm_yr_wk,
    c.weekday,
    c.wday,
    c.month,
    c.year,
    c.event_name_1,
    c.event_type_1,
    c.event_name_2,
    c.event_type_2,
    c.snap_CA,
    c.snap_TX,
    c.snap_WI,
    p.sell_price
FROM sales_long AS s
INNER JOIN calendar AS c
    ON s.d = c.d
LEFT JOIN sell_prices AS p
    ON s.item_id = p.item_id
   AND s.store_id = p.store_id
   AND c.wm_yr_wk = p.wm_yr_wk
ORDER BY series_id, date;
