-- Read-only SQL Server export for an authorized JYDB connection.
-- Keep every historical component; Flag=1 alone would exclude former members.
-- UpdateTime / XGRQ are vendor update fields, NOT automatically publication times.
-- Request original release / revision history separately before PIT admission.
DECLARE @FirstDate date = '2014-10-01';
DECLARE @LastExclusive date = '2026-11-01';

SELECT w.ID, w.IndexCode, idx.SecuCode AS IndexSecuCode,
       w.InnerCode, sec.SecuCode, sec.SecuMarket, sec.SecuAbbr,
       w.EndDate, w.Weight, w.InfoSource, w.UpdateTime, w.JSID
FROM LC_IndexComponentsWeight AS w
JOIN SecuMain AS idx ON idx.InnerCode = w.IndexCode
JOIN SecuMain AS sec ON sec.InnerCode = w.InnerCode
WHERE idx.SecuCode = '000852' AND idx.SecuCategory = 4
  AND w.EndDate >= @FirstDate AND w.EndDate < @LastExclusive
ORDER BY w.EndDate, w.InnerCode, w.UpdateTime, w.ID;

SELECT c.ID, c.IndexInnerCode, idx.SecuCode AS IndexSecuCode,
       c.SecuInnerCode, sec.SecuCode, c.SecuMarket,
       c.InDate, c.OutDate, c.Flag, c.XGRQ, c.JSID
FROM LC_IndexComponent AS c
JOIN SecuMain AS idx ON idx.InnerCode = c.IndexInnerCode
JOIN SecuMain AS sec ON sec.InnerCode = c.SecuInnerCode
WHERE idx.SecuCode = '000852' AND idx.SecuCategory = 4
  AND c.InDate < @LastExclusive
  AND (c.OutDate IS NULL OR c.OutDate >= @FirstDate)
ORDER BY c.InDate, c.SecuInnerCode, c.XGRQ, c.ID;
