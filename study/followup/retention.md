# Fresh comparator and incumbent test

## Decision and exposure

We saw the earlier calibration, test, initial feedback and matched continuation results, including the 2,560-start Button Press comparison. Those starts motivated the present test. The claim is a possible sign reversal when the reference policy changes. The earlier study did not specify the direct upper bound against the uninterrupted plan, a candidate retention control or randomization over trained planners. Existing results remain intact, including the failed five-point criterion. A strict sign contrast has no minimum practical effect size.

## Trial

Use fresh seeds 1300000 + 10000 t onward for task t = 1,2,3,4. Use 2048 starts per task for Reach, Push and Drawer Open, 4096 on Button Press. No exclusions or added cases. On each independent start randomly choose a planner uniformly from the 32 trained instances for that task (eight initializations by four planner roles). The draw is NumPy default_rng([seed,73159]).integers(32), indexed by 4 times the zero-based refit index plus the planner ID. This targets a mixture over these fixed instances with the same training examples. It does not estimate new-training or new-task uncertainty. It is a different estimand from the earlier single planner.

Use the same simulator, scripted approach, candidate generator and primary stock success as before. Select P,Q from 16 and W from 24, no execution deadline. Also compare the shared, sibling and first separate pure rerankers on that same two-plan shortlist. For separate use i XOR 2. Execute the first 14 commands of each distinct required initial plan. At the resulting observation generate the same 24 fresh proposals as in feedback.py. On every path compare the following continuation rules. Execute 14 more controls, including any native success in either half, for the same total time across rules.

- Keep the unmodified incumbent K.
- Replace it with the highest-ranked of all 24 fresh plans F.
- Score 23 fresh plans and the actual 14-step remainder of the incumbent, extended to 28 by repeating its last command solely as input to the existing model. Execute only the chosen first 14. Call this R. It tests the availability of the old plan with no priority bonus. Order ties favor fresh plans. The projection used for ranking can affect outcomes.
- As secondary sensitivities, record the best of 23 fresh alone and a second retention variant Z that appends zeros to the incumbent solely for ranking. No score includes outcome information. To measure attainable success in the fresh proposal set, also execute each fresh prefix for the initial W path and record whether any would succeed. This extra work is retrospective only.

## Comparison

For each continuation c let O_c be the better actual success of P and Q under c. W_c starts with the 24-plan winner then applies c. For each task report simultaneous exact paired sign intervals for five differences. (i) O_F − W_F, (ii) O_F − W_K, (iii) O_R − W_R, (iv) O_R − W_K, and (v) W_R − W_F. Allocate .05 over 20 contrasts with four tails per contrast, as in the earlier binomial limits. A sign reversal requires a strictly positive lower bound against the same-rule W and a strictly negative upper bound against W_K. Report any five-point lower or upper crossings separately. The comparison against W_K gives up one round of inference. A cheaper winning comparator is admissible under a maximum budget. It does not match latency. These statements cover any checker restricted to the specified two initial plans and forced continuation. No statement covers a checker free to keep the tail or change the second-stage policy unless explicitly evaluated. Include each task even if all conditional effects are zero. Secondary quantities include per-refit means, T=14 early hits, rescues, harms, retention choice, attainable prefixes, and actual reranker performance. No claims of general deployment safety or proof of mechanism.
