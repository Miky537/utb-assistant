#!/usr/bin/env python3
"""Classify paraphrase failures into bad/valid/ask categories."""

items = [
    (6, "informal", "Jaké předměty jsou v 1. ročníku Bc. SWI?", "Hele, jaké předměty máme v 1. ročníku?", "ask", "Drops programme name - too vague or valid student Q?"),
    (8, "informal", "Jaké jsou povivnné předměty v 1. ročníku Bc. SWI? (typo orig)", "Hele, jaké jsou povinné předměty prvního ročníku Bc. softwarové inženýrství?", "valid", "Fixed typo + informal, same intent"),
    (9, "short", "Jaké předměty jsou ve 2. ročníku Bc. SWI?", "Jaké předměty ve 2. ročníku na oboru software engineering?", "valid", "English name variant"),
    (12, "informal", "Jaký je kontakt na studijní oddělení FAI?", "Hele, kde je oddělení pro studenty v FAI?", "ask", "Asks WHERE not CONTACT info"),
    (12, "misspelled", "Jaký je kontakt na studijní oddělení FAI?", "Kde je přijímací a studijní oddělení pro FAI?", "ask", "Adds přijímací but still about studijní oddělení"),
    (12, "short", "Jaký je kontakt na studijní oddělení FAI?", "Začátek studia na FAI kdo ví, kde je přijímání?", "bad", "Completely different meaning"),
    (13, "informal", "Jaké úřední hodiny má studijní oddělení?", "Hele, jak jsou tam otevřené hodiny?", "ask", "Very vague, no mention of studijní oddělení"),
    (14, "rephrased", "Chci se přihlásit na Mgr., jaké jsou přijímací zkoušky?", "Kolik je příslibných zkušeních před vstupem na magisterskou?", "bad", "Nonsensical Czech"),
    (15, "informal", "Chci řešit stipendia, kdy mám přijít na studijní oddělení?", "Hele, kde se mám zeptat na stipendia?", "ask", "WHERE vs WHEN - different but related"),
    (15, "misspelled", "Chci řešit stipendia, kdy mám přijít na studijní oddělení?", "Kde přijímací oddělení je?", "bad", "Lost stipendia context entirely"),
    (15, "rephrased", "Chci řešit stipendia, kdy mám přijít na studijní oddělení?", "Jak se dostane do stupendií?", "ask", "HOW to get stipendium vs WHEN to come"),
    (23, "rephrased", "Jak podat přihlášku ke studiu na FAI?", "Proč je to tak složité se zaregistrovat na FAI?", "bad", "Complaint, not a how-to question"),
    (24, "misspelled", "Do kdy se podává přihláška na Bc.?", "Jak dlouho mám k tomuto datu?", "bad", "Lost all context"),
    (25, "short", "Jak požádat o stipendium na FAI?", "Kde najdu formulář pro přihlášku ke stipendiu na faI?", "valid", "More specific but same intent"),
    (25, "rephrased", "Jak požádat o stipendium na FAI?", "Co musím udělat, abych získal stipendium?", "valid", "Perfect paraphrase"),
    (26, "misspelled", "Jaké typy stipendií existují na FAI UTB?", "Hele, jaké jsou vlastně stipendy na naší škole?", "valid", "Informal + slang"),
    (32, "rephrased", "Jak získat potvrzení o studiu?", "Můžete mi říct, jak si mohu prohlédnout dokument potvrzující můj účast?", "valid", "Verbose but same intent"),
    (39, "short", "Kolik kreditů potřebuji pro postup do dalšího ročníku?", "Kolik kreditů musím mít, abych mohl jít dál?", "valid", "Good paraphrase"),
    (42, "short", "Jak funguje opakování předmětu na FAI?", "Jak funguje předmětům opakování v programu FAI?", "valid", "Grammatically weird but valid intent"),
    (44, "informal", "Jak přerušit studium na FAI UTB?", "Hele, jak se to udělá s přestupem na jinou fakultu?", "bad", "Transfer != suspension"),
    (44, "misspelled", "Jak přerušit studium na FAI UTB?", "Jak mám odejít z UTB FAI?", "ask", "odejít = ukončení, not přerušení?"),
    (44, "rephrased", "Jak přerušit studium na FAI UTB?", "Jak se odhlásit z fakulty informatiky?", "ask", "odhlásit could mean either"),
    (45, "informal", "Jak ukončit studium na FAI?", "Hele, jak ukončit školu na FAI?", "valid", "Same intent informal"),
    (45, "misspelled", "Jak ukončit studium na FAI?", "Jak se dostaneš ven z těch studií?", "valid", "Informal but same intent"),
    (45, "short", "Jak ukončit studium na FAI?", "Kdy odejdu ze školy?", "bad", "WHEN vs HOW"),
    (45, "rephrased", "Jak ukončit studium na FAI?", "Mám už dost studia na fakultě aplikovaných věd?", "bad", "Wrong faculty + not a how-to"),
    (46, "informal", "jak přerušit studium", "Hele, jak to končit na škole?", "ask", "končit = ukončení, not přerušení?"),
    (46, "misspelled", "jak přerušit studium", "Co musí udělat student, aby opustil studia?", "ask", "opustil = ukončení, not přerušení?"),
    (46, "rephrased", "jak přerušit studium", "Proč je lepší přestat studovat než selhat?", "bad", "Philosophy, not how-to"),
    (47, "misspelled", "jak ukončit studium", "Kde je to přijímací řízení pro odchod ze školy?", "bad", "Nonsensical"),
    (47, "short", "jak ukončit studium", "Jak si vybrat, že už se dál neučil?", "ask", "Weird Czech but maybe valid?"),
    (47, "rephrased", "jak ukončit studium", "Můžu odejít z univerzity kdykoliv?", "valid", "Valid question, different angle"),
    (48, "informal", "Žádost o přerušení studia", "Hele, jak se to dělá, že chci zkusit jiný směr života?", "bad", "Way too vague"),
    (48, "short", "Žádost o přerušení studia", "Jak se dostane člověk do pauzy od studií?", "valid", "Creative but valid = přerušení"),
    (48, "rephrased", "Žádost o přerušení studia", "Může se student rozhodnout a nechodit do školy?", "ask", "Vague - could be anything"),
    (49, "rephrased", "Žádost o ukončení studia", "Jak mám odejít ze školy?", "valid", "Valid paraphrase"),
    (51, "short", "Jaké jsou poplatky za studium na FAI UTB?", "Kolik stojí studium na Fakultě aplikované informatiky UTB?", "valid", "Perfect paraphrase!"),
    (52, "short", "Jak kontaktovat konkrétního vyučujícího na FAI?", "Kde najít přijímací formulář pro kontaktování pedagoga?", "bad", "přijímací formulář nonsense"),
    (55, "informal", "Kde najdu důležité dokumenty a formuláře pro studenty FAI?", "Hele, kde jsou ty důležité papíry?", "ask", "Very vague but student-like?"),
    (55, "misspelled", "Kde najdu důležité dokumenty a formuláře pro studenty FAI?", "Dokumenty a formuláře pro studenty FAI kde mám najít?", "valid", "Just weird word order"),
    (55, "rephrased", "Kde najdu důležité dokumenty a formuláře pro studenty FAI?", "Ještě jednou otázka - kde je to, co potřebuju?", "bad", "Way too vague"),
]

print("=== CLEARLY BAD - will remove ({}) ===".format(sum(1 for *_, cat, _ in items if cat == "bad")))
for tn, vt, orig, para, cat, reason in items:
    if cat == "bad":
        print(f"  [{tn}] {vt}: {para[:65]}  -- {reason}")

print()
print("=== VALID - retrieval issue ({}) ===".format(sum(1 for *_, cat, _ in items if cat == "valid")))
for tn, vt, orig, para, cat, reason in items:
    if cat == "valid":
        print(f"  [{tn}] {vt}: {para[:65]}  -- {reason}")

print()
print("=== NEED YOUR CALL ({}) ===".format(sum(1 for *_, cat, _ in items if cat == "ask")))
for tn, vt, orig, para, cat, reason in items:
    if cat == "ask":
        print(f"  [{tn}] {vt}")
        print(f"      ORIG: {orig}")
        print(f"      PARA: {para}")
        print(f"      ISSUE: {reason}")
        print()
