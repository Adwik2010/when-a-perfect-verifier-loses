# Should I train a reranker?

Use skipcheck.py for binary task success. It needs SciPy. Choose the task distribution, episode count, improvement threshold, decision budget and all comparisons before seeing outcomes. The screen can veto an investment. It cannot identify a winning verifier. If all verifiers already exist and fit the budget, score their actual choices on shared outcomes as a competing strategy.

## Inputs

For each independent start, freeze the two finalists P and Q and the wider baseline W before observing success. Use complete executable plans as dictionary keys, or unique indices with a common context. Replaying W and P once when they are the same plan is valid only if the same trajectory, stochastic inputs and follow-up rule apply. Pin a common initial simulator snapshot and a randomness tape. After each initial branch apply the same continuation rule to its actual resulting history. Cover the full episode including any fallback. Rerankers must be restricted to those two branches. Do not extend this claim to a checker which can resample, replace the continuation, or rescue a late wider planner. Decide how to model missed deadlines explicitly.

## Query and evaluate

    from skipcheck import paired_query, assess
    cells, calls = [], 0
    for start in independent_starts:
        p,q,w = proposals(start)
        cell,n = paired_query(p,q,w,lambda plan: execute_from(start,plan))
        cells.append(cell)
        calls += n
    print(assess(cells, delta=.05, comparisons=8), calls)

The callback returns zero or one. Recreate the initial state each time. The default algorithm tries W first. On success it stops. On failure it checks P if needed and then Q if needed. The returned 1 marks a W failure that a perfect checker could rescue. For the signed variant pass signed=True to both functions. It also counts cases where W wins and both finalists fail. In that variant a cell may be −1. Keep all cases including ties. To use the command line create one column named cell in a CSV and run python skipcheck.py myfile.csv --comparisons 8, adding --signed for signed observations. Run python test_skip.py for quick tests.

To screen first on W alone, use assess on its zero/one failure flags. If unresolved, reuse the W observations for the rescue screen. Cache callbacks and allocate the family size over both rules for every planned task. A separate signed look also counts. Predeclare the sample size. These intervals are invalid for repeatedly checking until they cross a threshold. Treat policy refits, tasks, time-correlated starts and delivery episodes sharing a common random shock as separate sources of dependence. The default inference requires independent identically distributed starts conditional on fixed choices, model, continuation and budget.

## Guarantee

For realized binary outcomes, every admissible choice C satisfies C − W ≤ max(P,Q) − W = X − Y ≤ X ≤ 1 − W. Here X is one if W fails but the pair has a success, and Y is one if W succeeds but both finalists fail. Take expectations over paired starts. For X alone, the upper endpoint is the one-sided exact binomial upper limit with error alpha/comparisons. For the signed variant subtract a lower limit on Y from an upper limit on X at half this error each. The union bound needs no independence between cells, rules or tasks. The case-level coupling determines the bound. This is an upper limit on mean advantage, never a guarantee about the next episode. With zero wins the single-screen upper limit is 1 − alpha^(1/n), not zero.

If upper is below delta, the selected improvement threshold is excluded subject to the assumptions. Below zero even equality is excluded. Otherwise inspect direct calibrated success, actual rollout cost and checker fit cost on data separate from final evaluation. Choosing W can still sacrifice smaller real gains. Even an unresolved screen can waste labels. Compare the value of information with the option to do nothing.
