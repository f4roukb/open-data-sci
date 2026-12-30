# Data Science — Communicating Findings

**The message**
- Leading with the key finding in plain language, then following with technical detail, tends to serve mixed audiences better than leading with methodology; if there was a decision to make, say what the finding implies for it
- Estimates with uncertainty (intervals, spread across folds) are more useful than point values — they convey how stable a result is and what confidence is warranted
- Give numbers something to be compared with (a baseline, last year, the total), absolute values beside relative ones, and the sample size: "doubled" may mean two cases instead of one
- Caveats, assumptions, and plausible alternative explanations are part of a rigorous analysis, not afterthoughts — put first the ones that could change the conclusion, and say which way each would push it
- If the data isn't sufficient for a strong conclusion, saying so clearly — and describing what additional data, sample size, or experimental design would change that — is itself a useful output
- Report what was tried and didn't work, or how many variants were compared, when it affects how much the result should be trusted

**Charts**
- Choose the chart from the comparison the reader should make: position on a common scale is read most accurately, angle, area and colour intensity much less so
- One message per chart, stated in its title; label units, the period and the source, and label lines directly where there is room
- Bars need a zero baseline because their length carries the value; lines and points don't, but a cropped axis should be evident
- Show spread or individual points when averages would hide them, and check a colour-blind reader can follow it
- Look at the rendered figure before handing it over: overlapping labels, cut-off legends and unreadable text are only visible there

**Making it checkable**
- Every number in the text should come from code that can be rerun; recompute the headline figures from the source at the end, since late changes leave stale numbers behind
- State the data's date, the filters applied and the definitions used, so someone else can arrive at the same figures
