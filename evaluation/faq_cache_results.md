# FAQ cache evaluation

Calibration set: `faq_cache_calibration.json` (25 queries)

## Metrics
- **Precision:** 0.000
- **Recall:**    0.000
- **FP rate:**   0.000
- Counts: TP=0 FP=0 FN=10 TN=15

## Latency (ms)
- p50: **51.8** ms
- p95: **6820.0** ms

## Per-query results

| Query | Kind | Expected | Predicted | Top1 | Top2 | Latency ms |
|---|---|---|---|---|---|---|
| kdy ma uredko otevreno | exact_paraphrase | faq_uradni_hodiny | — | 0.474 | 0.422 | 9714.0 |
| Kdy má otevřeno studijní oddělení? | exact_paraphrase | faq_uradni_hodiny | — | 0.811 | 0.728 | 55.3 |
| kdy probiha predzapis | exact_paraphrase | faq_predzapis | — | 0.824 | 0.783 | 52.6 |
| jak to funguje s tim isic | exact_paraphrase | faq_isic | — | 0.778 | 0.734 | 53.4 |
| kolik kreditu potrebuju aby me nevyhodili | exact_paraphrase | faq_kreditove_limity | — | 0.881 | 0.867 | 67.5 |
| V jakých hodinách je studijní oddělení FAI přístupné student | formal_paraphrase | faq_uradni_hodiny | — | 0.826 | 0.823 | 52.5 |
| Jaký je minimální počet kreditů pro postup do dalšího ročník | formal_paraphrase | faq_kreditove_limity | — | 0.782 | 0.779 | 50.2 |
| Jakým způsobem probíhá předzápis povinně volitelných předmět | formal_paraphrase | faq_predzapis | — | 0.747 | 0.694 | 49.9 |
| Za jakých podmínek a v jaké výši je přiznáváno prospěchové s | formal_paraphrase | faq_prospechove_stipendium | — | 0.907 | 0.891 | 52.7 |
| Jaký je postup pro vydání nebo aktivaci průkazu ISIC na UTB? | formal_paraphrase | faq_isic | — | 0.763 | 0.727 | 49.8 |
| Jaká je adresa studijního oddělení FAI? | same_topic_diff_intent | — | — | 0.968 | 0.967 | 50.0 |
| Kdo pracuje na studijním oddělení FAI? | same_topic_diff_intent | — | — | 0.896 | 0.894 | 49.5 |
| Kdy začíná předzápis a kdo ho organizuje? | same_topic_diff_intent | — | — | 0.820 | 0.810 | 54.2 |
| Kde si mohu stáhnout formulář pro prominutí kreditu? | same_topic_diff_intent | — | — | 0.671 | 0.670 | 49.5 |
| Jak dlouho platí ISIC průkaz a kde ho mohu dobít? | same_topic_diff_intent | — | — | 0.803 | 0.797 | 49.8 |
| stipendium kolej ubytovani | keyword_overlap_negative | — | — | 0.778 | 0.767 | 51.9 |
| kredity predmety zapis | keyword_overlap_negative | — | — | 0.617 | 0.588 | 51.0 |
| studijni oddeleni kontakt email | keyword_overlap_negative | — | — | 0.769 | 0.758 | 49.5 |
| prospechove vysledky ročník hodnocení | keyword_overlap_negative | — | — | 0.522 | 0.481 | 49.6 |
| isic sleva mhd doprava | keyword_overlap_negative | — | — | 0.522 | 0.518 | 50.5 |
| Jaké je dnes počasí v Praze? | out_of_scope | — | — | 0.459 | 0.442 | 53.4 |
| Napiš mi recept na svíčkovou. | out_of_scope | — | — | 0.518 | 0.467 | 50.9 |
| Jak se přihlásit na Facebook? | out_of_scope | — | — | 0.636 | 0.633 | 51.8 |
| Co je to Python generator? | out_of_scope | — | — | 0.434 | 0.432 | 58.8 |
| Kdo vyhrál mistrovství světa ve fotbale 2022? | out_of_scope | — | — | 0.392 | 0.373 | 55.1 |
