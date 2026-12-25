# Taiwan open data attribution

Securities and Futures Bureau, Financial Supervisory Commission, Taiwan, R.O.C. / Taiwan Futures Exchange (TAIFEX), 2002–2026.

- [Options daily trading information, catalogue 11320](https://data.gov.tw/en/datasets/11320), daily TXO records, editions 2002 through December 2026.
- [Futures daily trading market, catalogue 11319](https://data.gov.tw/en/datasets/11319), daily TX records, editions 2002 through December 2026.

The public data are available under the [Open Government Data License, version 1.0](https://data.gov.tw/en/license). Reuse and redistribution are subject to its terms, including attribution. Retain this notice with copies and derivatives. Official Chinese text at https://data.gov.tw/license . The providers give no endorsement or warranty.

Better-ARIMA uses modified extracts from the regular session of monthly contracts. Processing includes decoding, filtering, joining TX to TXO, calendar adjustment, removal of rows without two-sided quotes for the option panel, normalization and calculation of model outputs. TX closes are kept separately for the return series. The public data are distinct from the code license. The file better_arima/data/manifest.json lists the 38 TAIFEX source URLs, the response SHA-256 digests and the two derived file SHA-256 digests. The main panel stops on 2026-11-30. The optional december/manifest.json documents two additional responses covering 2026-12-01 to 2026-12-22. Later source revisions may change the responses.

The historical/manifest.json file documents the 32 annual TX and TXO responses for 2002–2017 retained separately from the modern panel. Earlier archives do not have a regular/after-hours indicator. Only regular sessions are used when the indicator exists. The historical archive has 405,267 derived two-sided option quotes. Calendar calculations are research conventions. The option and futures marks are quotes. They do not guarantee fills or simultaneity.
