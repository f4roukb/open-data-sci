# Machine Learning — Problem Framing

- Before writing any code, the prediction task is worth thinking through carefully: what exactly is being predicted, at what point in time, using what information, and with what tolerance for different kinds of errors
- Working backwards from the decision helps: who acts on the prediction, what they can do, how many cases they can handle, and how far ahead they need it — this often settles the target, the horizon and the metric at once
- The same need can be framed as classification, regression, ranking, forecasting, survival (time until an event, with some cases still open) or anomaly detection; the framing that matches the decision usually beats the one that matches a familiar algorithm
- Whether a model is needed at all deserves an honest answer: a rule, a lookup or a query may serve as well and be easier to run
- Label quality often determines the ceiling on model performance more than architecture does — severe imbalance, label noise, delayed labels, and ambiguous labelling criteria are worth surfacing early; reading a sample of labelled cases is the fastest check
- Labels are often a proxy (clicks for interest, arrests for crime) or exist only for cases someone chose to act on (repayment is known only for loans that were granted); a model learns the proxy and the selection too
- The data modality (tabular, text, image, time series, graph) and available volume should inform the range of approaches worth considering
- Leakage — features computed using information that wouldn't be available at prediction time — is the most common source of over-optimistic evaluation results; for each feature, ask when its value becomes known and whether it could be a consequence of the target
- Agreeing beforehand on the baseline to beat and the improvement that would justify using the model prevents moving the goalposts later
- When predictions affect people, find out which attributes may not be used and which groups to check, noting that dropping an attribute doesn't remove the columns that stand in for it
