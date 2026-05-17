# FAQ cache evaluation

Calibration set: `faq_cache_calibration.json` (25 queries)

## Metrics
- **Precision:** 0.727
- **Recall:**    0.800
- **FP rate:**   0.200
- Counts: TP=8 FP=3 FN=2 TN=12

## Latency (ms)
- p50: **52.4** ms
- p95: **6805.2** ms

## Per-query results

| Query | Kind | Expected | Predicted | Top1 | Top2 | Latency ms |
|---|---|---|---|---|---|---|
| kdy ma uredko otevreno | exact_paraphrase | faq_uradni_hodiny | faq_uradni_hodiny | 0.781 | 0.656 | 9695.6 |
| Kdy má otevřeno studijní oddělení? | exact_paraphrase | faq_uradni_hodiny | faq_uradni_hodiny | 0.953 | 0.857 | 53.3 |
| kdy probiha predzapis | exact_paraphrase | faq_predzapis | faq_predzapis | 0.824 | 0.783 | 52.3 |
| jak to funguje s tim isic | exact_paraphrase | faq_isic | — | 0.778 | 0.734 | 51.6 |
| kolik kreditu potrebuju aby me nevyhodili | exact_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 0.928 | 0.881 | 54.1 |
| V jakých hodinách je studijní oddělení FAI přístupné student | formal_paraphrase | faq_uradni_hodiny | faq_uradni_hodiny | 1.000 | 0.946 | 52.1 |
| Jaký je minimální počet kreditů pro postup do dalšího ročník | formal_paraphrase | faq_kreditove_limity | faq_kreditove_limity | 1.000 | 0.842 | 54.4 |
| Jakým způsobem probíhá předzápis povinně volitelných předmět | formal_paraphrase | faq_predzapis | faq_predzapis | 0.924 | 0.784 | 52.0 |
| Za jakých podmínek a v jaké výši je přiznáváno prospěchové s | formal_paraphrase | faq_prospechove_stipendium | faq_prospechove_stipendium | 0.995 | 0.922 | 51.5 |
| Jaký je postup pro vydání nebo aktivaci průkazu ISIC na UTB? | formal_paraphrase | faq_isic | — | 0.775 | 0.763 | 51.4 |
| Jaká je adresa studijního oddělení FAI? | same_topic_diff_intent | — | faq_lokace_studijni_odd | 1.000 | 0.980 | 60.7 |
| Kdo pracuje na studijním oddělení FAI? | same_topic_diff_intent | — | — | 0.929 | 0.896 | 51.8 |
| Kdy začíná předzápis a kdo ho organizuje? | same_topic_diff_intent | — | faq_predzapis | 0.820 | 0.810 | 55.7 |
| Kde si mohu stáhnout formulář pro prominutí kreditu? | same_topic_diff_intent | — | — | 0.692 | 0.687 | 54.2 |
| Jak dlouho platí ISIC průkaz a kde ho mohu dobít? | same_topic_diff_intent | — | faq_isic | 0.853 | 0.809 | 50.1 |
| stipendium kolej ubytovani | keyword_overlap_negative | — | — | 0.778 | 0.767 | 52.5 |
| kredity predmety zapis | keyword_overlap_negative | — | — | 0.617 | 0.616 | 52.1 |
| studijni oddeleni kontakt email | keyword_overlap_negative | — | — | 0.778 | 0.769 | 49.4 |
| prospechove vysledky ročník hodnocení | keyword_overlap_negative | — | — | 0.522 | 0.518 | 49.7 |
| isic sleva mhd doprava | keyword_overlap_negative | — | — | 0.564 | 0.548 | 60.7 |
| Jaké je dnes počasí v Praze? | out_of_scope | — | — | 0.497 | 0.482 | 52.4 |
| Napiš mi recept na svíčkovou. | out_of_scope | — | — | 0.518 | 0.483 | 54.2 |
| Jak se přihlásit na Facebook? | out_of_scope | — | — | 0.636 | 0.633 | 52.8 |
| Co je to Python generator? | out_of_scope | — | — | 0.434 | 0.432 | 50.2 |
| Kdo vyhrál mistrovství světa ve fotbale 2022? | out_of_scope | — | — | 0.392 | 0.381 | 54.3 |
