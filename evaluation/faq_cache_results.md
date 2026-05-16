# FAQ cache evaluation

Calibration set: `faq_cache_calibration.json` (25 queries)

## Metrics
- **Precision:** 0.600
- **Recall:**    0.600
- **FP rate:**   0.267
- Counts: TP=6 FP=4 FN=4 TN=11

## Latency (ms)
- p50: **160.9** ms
- p95: **12571.7** ms

## Per-query results

| Query | Kind | Expected | Predicted | Top1 | Top2 | Latency ms |
|---|---|---|---|---|---|---|
| kdy ma uredko otevreno | exact_paraphrase | faq_uradni_hodiny | — | 0.656 | 0.644 | 17645.5 |
| Kdy má otevřeno studijní oddělení? | exact_paraphrase | faq_uradni_hodiny | faq_uradni_hodiny | 0.858 | 0.811 | 191.7 |
| kdy probiha predzapis | exact_paraphrase | faq_predzapis | faq_predzapis | 0.824 | 0.783 | 93.6 |
| jak to funguje s tim isic | exact_paraphrase | faq_isic | — | 0.778 | 0.734 | 160.9 |
| kolik kreditu potrebuju aby me nevyhodili | exact_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 0.881 | 0.867 | 732.6 |
| V jakých hodinách je studijní oddělení FAI přístupné student | formal_paraphrase | faq_uradni_hodiny | faq_uradni_hodiny | 0.946 | 0.839 | 100.1 |
| Jaký je minimální počet kreditů pro postup do dalšího ročník | formal_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 0.782 | 0.779 | 92.2 |
| Jakým způsobem probíhá předzápis povinně volitelných předmět | formal_paraphrase | faq_predzapis | — | 0.747 | 0.694 | 111.8 |
| Za jakých podmínek a v jaké výši je přiznáváno prospěchové s | formal_paraphrase | faq_prospechove_stipendium | faq_prospechove_stipendium | 0.907 | 0.891 | 698.5 |
| Jaký je postup pro vydání nebo aktivaci průkazu ISIC na UTB? | formal_paraphrase | faq_isic | — | 0.763 | 0.727 | 88.4 |
| Jaká je adresa studijního oddělení FAI? | same_topic_diff_intent | — | faq_lokace_studijni_odd | 0.968 | 0.967 | 114.7 |
| Kdo pracuje na studijním oddělení FAI? | same_topic_diff_intent | — | faq_lokace_studijni_odd | 0.896 | 0.894 | 642.9 |
| Kdy začíná předzápis a kdo ho organizuje? | same_topic_diff_intent | — | faq_predzapis | 0.820 | 0.810 | 237.6 |
| Kde si mohu stáhnout formulář pro prominutí kreditu? | same_topic_diff_intent | — | — | 0.671 | 0.670 | 97.4 |
| Jak dlouho platí ISIC průkaz a kde ho mohu dobít? | same_topic_diff_intent | — | faq_isic | 0.803 | 0.797 | 108.8 |
| stipendium kolej ubytovani | keyword_overlap_negative | — | — | 0.778 | 0.767 | 409.8 |
| kredity predmety zapis | keyword_overlap_negative | — | — | 0.617 | 0.588 | 478.2 |
| studijni oddeleni kontakt email | keyword_overlap_negative | — | — | 0.769 | 0.758 | 103.8 |
| prospechove vysledky ročník hodnocení | keyword_overlap_negative | — | — | 0.522 | 0.481 | 150.4 |
| isic sleva mhd doprava | keyword_overlap_negative | — | — | 0.522 | 0.518 | 207.4 |
| Jaké je dnes počasí v Praze? | out_of_scope | — | — | 0.497 | 0.482 | 77.5 |
| Napiš mi recept na svíčkovou. | out_of_scope | — | — | 0.518 | 0.467 | 192.9 |
| Jak se přihlásit na Facebook? | out_of_scope | — | — | 0.636 | 0.633 | 286.9 |
| Co je to Python generator? | out_of_scope | — | — | 0.434 | 0.432 | 118.0 |
| Kdo vyhrál mistrovství světa ve fotbale 2022? | out_of_scope | — | — | 0.392 | 0.373 | 208.7 |
