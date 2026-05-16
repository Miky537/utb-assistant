# FAQ cache evaluation

Calibration set: `faq_cache_calibration.json` (25 queries)

## Metrics
- **Precision:** 0.400
- **Recall:**    0.400
- **FP rate:**   0.353
- Counts: TP=4 FP=6 FN=6 TN=11

## Latency (ms)
- p50: **51.6** ms
- p95: **6867.7** ms

## Per-query results

| Query | Kind | Expected | Predicted | Top1 | Top2 | Latency ms |
|---|---|---|---|---|---|---|
| kdy ma uredko otevreno | exact_paraphrase | faq_uradni_hodiny | — | 0.474 | 0.422 | 9784.2 |
| Kdy má otevřeno studijní oddělení? | exact_paraphrase | faq_uradni_hodiny | faq_lokace_studijni_odd | 0.811 | 0.728 | 56.0 |
| kdy probiha predzapis | exact_paraphrase | faq_predzapis | faq_predzapis | 0.824 | 0.783 | 54.4 |
| jak to funguje s tim isic | exact_paraphrase | faq_isic | — | 0.778 | 0.734 | 52.1 |
| kolik kreditu potrebuju aby me nevyhodili | exact_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 0.881 | 0.867 | 56.5 |
| V jakých hodinách je studijní oddělení FAI přístupné student | formal_paraphrase | faq_uradni_hodiny | faq_lokace_studijni_odd | 0.826 | 0.823 | 62.4 |
| Jaký je minimální počet kreditů pro postup do dalšího ročník | formal_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 0.782 | 0.779 | 50.3 |
| Jakým způsobem probíhá předzápis povinně volitelných předmět | formal_paraphrase | faq_predzapis | — | 0.747 | 0.694 | 50.0 |
| Za jakých podmínek a v jaké výši je přiznáváno prospěchové s | formal_paraphrase | faq_prospechove_stipendium | faq_prospechove_stipendium | 0.907 | 0.891 | 51.4 |
| Jaký je postup pro vydání nebo aktivaci průkazu ISIC na UTB? | formal_paraphrase | faq_isic | — | 0.763 | 0.727 | 49.4 |
| Jaká je adresa studijního oddělení FAI? | same_topic_diff_intent | — | faq_lokace_studijni_odd | 0.968 | 0.967 | 49.2 |
| Kdo pracuje na studijním oddělení FAI? | same_topic_diff_intent | — | faq_lokace_studijni_odd | 0.896 | 0.894 | 50.4 |
| Kdy začíná předzápis a kdo ho organizuje? | same_topic_diff_intent | — | faq_predzapis | 0.820 | 0.810 | 52.0 |
| Kde si mohu stáhnout formulář pro prominutí kreditu? | same_topic_diff_intent | — | — | 0.671 | 0.670 | 49.4 |
| Jak dlouho platí ISIC průkaz a kde ho mohu dobít? | same_topic_diff_intent | — | faq_isic | 0.803 | 0.797 | 50.4 |
| stipendium kolej ubytovani | keyword_overlap_negative | — | — | 0.778 | 0.767 | 52.9 |
| kredity predmety zapis | keyword_overlap_negative | — | — | 0.617 | 0.588 | 54.2 |
| studijni oddeleni kontakt email | keyword_overlap_negative | — | — | 0.769 | 0.758 | 51.6 |
| prospechove vysledky ročník hodnocení | keyword_overlap_negative | — | — | 0.522 | 0.481 | 50.4 |
| isic sleva mhd doprava | keyword_overlap_negative | — | — | 0.522 | 0.518 | 50.0 |
| Jaké je dnes počasí v Praze? | out_of_scope | — | — | 0.459 | 0.442 | 48.8 |
| Napiš mi recept na svíčkovou. | out_of_scope | — | — | 0.518 | 0.467 | 54.8 |
| Jak se přihlásit na Facebook? | out_of_scope | — | — | 0.636 | 0.633 | 53.3 |
| Co je to Python generator? | out_of_scope | — | — | 0.434 | 0.432 | 50.6 |
| Kdo vyhrál mistrovství světa ve fotbale 2022? | out_of_scope | — | — | 0.392 | 0.373 | 58.4 |
