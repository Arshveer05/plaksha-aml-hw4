## 1. AUC and score values

AUC is the probability that a randomly chosen holder ranks above a non-holder, with half credit for a tie. Any strictly increasing transformation of the cosine preserves every pair's ordering and therefore AUC. The Brier score, the mean squared difference between a predicted holding probability and the observed 0 or 1, measures probability accuracy. A calibrated probability of 0.10 should correspond to ownership about 10% of the time. The score can look favourable for a base-rate predictor when holders are rare. A cosine needs calibration before it can serve as a probability.

## 2. Embedding construction

I build a matrix H of recency-weighted ownership and relative position size, standardised by stock and adjusted for broad manager activity. Its rank-14 approximation minimises the squared Frobenius reconstruction error, ‖H − UVᵀ‖². I project stock profiles, including SIC-peer estimates for cold IPOs, into those directions and append breadth and IPO participation before normalising. A missing position in a public eligible filing contributes zero, while an unfiled quarter contributes no observation. Sixteen dimensions can smooth away specialist preferences, distinct strategies within an industry and variation in the timing of purchases.

## 3. Identical stock vectors

Yes. If investors with high cosine scores are consistently more likely to participate in IPOs, one common investor ranking can yield a high Test 1 AUC. On Test 2, both listings give investor i the same score and both give investor j the same score. Swapping the assignments leaves the total unchanged, so every comparison ties and the score is 0.5. A high Test 1 score can reflect general IPO participation. The crossed comparisons tell us whether the model can distinguish which investor fits which listing.

## 4. Two further decisions

**Portfolio crowding.** A risk desk could flag stocks with similar investor bases when estimating where simultaneous redemptions might create selling pressure. I would verify against fuller ownership data, turnover, liquidity and realised returns during stress periods.

**Valuation peer selection.** A valuation team could use stock-vector similarity to propose comparables that appeal to a similar investor base. Before using them in a multiple, I would compare revenue models, growth, margins, size and leverage. Shared ownership may reflect a broad strategy rather than similar fundamentals.

## 5. What 13F holdings reveal

An index tracker may hold a company to follow its benchmark, independent of an analyst's view. Conversely, an interested manager may report no position because the IPO allocation was too small or unavailable. I would validate the rankings against anonymised order books from future offerings, using whether an invited investor submitted a substantive bid before allocation as the outcome. Comparing similarly accessible investors and separating index-driven funds would help distinguish demand from portfolio rules or allocation constraints.

## 6. Widespread adoption

Shared tools would lower the cost of building an outreach list, but a bank would gain little advantage from the ranking if competitors had the same inputs. Overlapping lists could overload prominent investors, raise competition for allocations and leave suitable smaller funds under-contacted. Issuers might organise roadshows around the predicted demand and overlook alternative sources of capital. Investors might ration meetings or seek earlier access. A bank could still distinguish itself through investor relationships, proprietary bid feedback and deliberate outreach beyond the standard list.
