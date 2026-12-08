# HW4 · Model design

## Data and timing

I used the supplied 2025 holdings, report dates, company IDs and listing dates. For the final fit, I included only 13Fs with filing dates on or before 2 March 2026. I joined each stock by CIK to an SIC classification from a dated public SEC filing. `external.parquet` records the code, filing date, form and source URL for all 197 stocks. For a 2026 IPO, the company's own SIC filing had to precede its supplied listing date. Its holdings were unavailable. I used no pre-trained models or post-cutoff 13F outcomes.

An exposure is one public manager filing for a quarter in which a stock traded by quarter-end. Within that exposure, a row in `holdings.csv` is a position, including the five rows with a reported value of zero. A missing position in a public filing contributes zero and a missing filing contributes no exposure. I combine the ownership indicator (90%) with the log-transformed position value as a fraction of the manager's holdings in the supplied universe (10%). The four quarters receive weights of 0.48, 0.62, 0.80 and 1 in order. Each weighted rate has a small prior towards the stock's observed mean.

## Shared space and cold start

I standardise each stock's manager profile, shrink thinly held profiles and partially remove an overall breadth-and-size component. For historical IPOs, I also partially remove general IPO participation so the stock profile can represent which investors favour that particular company. I form industry profiles by averaging other stocks' adjusted profiles, weighted by holder support and SIC similarity. Exact matches carry the most weight, then three-digit, two-digit and broad-division matches. A fixed shrinkage term pulls estimates towards zero when peers offer little evidence. For established stocks, 88% of the profile comes from their own history and 12% from industry peers. For listed IPOs, own history gets more weight as the holder count grows. A truly cold IPO uses a 55:45 blend of established-sector and earlier-IPO sector profiles. Those earlier IPO peers come from public 13Fs at the cutoff.

The top 14 left singular directions of the adjusted holdings matrix give a common manager basis. I project every stock profile onto it. The manager and stock coordinates split the retained singular values with reciprocal quarter-power scaling. The last two dimensions are manager breadth and IPO participation. Breadth combines the number and value of incumbent positions. IPO participation comes from a smoothed 2025 IPO holding rate. Before any IPO reports are available in a historical fold, narrower incumbent portfolios proxy for specialist participation. I give established stocks a small breadth loading and IPOs a separate participation loading. After unit normalisation, the dot product is the cosine. Every evaluation uses the same two tables.

## Historical checks

I froze the portfolio information on 30 June, 30 September and 15 November 2025. Within each corresponding IPO window, the target's SIC had to come from a public filing before its listing. I evaluated ownership at the first quarter-end on or after listing and within-window crossed matches among the relevant filers. For the new-holding proxy, I compared March to September, June to December, and September to December. I grouped candidates by baseline popularity, required at least three new owners, and limited the comparison to managers observable in both periods. I had no corporate-action screen for this proxy. The IPO proxies covered 22 listings and 127 listing pairs. The third proxy covered 438 manager-fold observations.

| 2025 setting | IPO AUC | Crossed-match accuracy | New-holding AUC |
| --- | ---: | ---: | ---: |
| Inverse breadth for IPOs and popularity for established stocks | 0.5826 | 0.5000 | 0.5507 |
| Industry-heavy cold start | 0.5500 | 0.6717 | 0.6141 |
| Selected blend | 0.6563 | 0.6834 | 0.6155 |
| Selected blend with binary holdings only | 0.6481 | 0.6669 | 0.6178 |

The selected blend improved both IPO proxies over the rank baselines. The binary version did slightly better for new holdings, so the small value weight was a trade-off across tasks. The same historical folds informed model selection, so these figures are descriptive and can overstate generalisation. SIC also groups together companies with different business models and offering sizes, which can give some cold IPOs identical rankings.
