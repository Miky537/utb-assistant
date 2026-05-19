# Sprint 21 — gemma4:26b-a4b-it-q4_K_M (think:False, num_ctx=16384, judged by qwen3:14b)

N = 225

## [001] FAITHFUL — Děkan FAI — aktuální osoba

**Q:** Kdo je děkan FAI UTB?

**A:** Děkanem FAI UTB je **doc. Ing. Jiří Vojtěšek, Ph.D.**

**Zdroje:**
- [Členové kolegia děkana FAI](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ostatni-organy-fakulty/kolegium-dekana/clenove-kolegia-dekana-fai/)
- [Akademický senát UTB zvolil kandidátem na jmenování rektorem doc. Adámka, emeritního děkana FAI](https://fai.utb.cz/aktuality-akce/akademicky-senat-utb-zvolil-kandidatem-na-jmenovani-rektorem-doc-adamka-emeritniho-dekana-fai/)
- [Děkan FAI](https://fai.utb.cz/o-fakulte/zak

**Reason:** Tvrzení, že děkanem FAI UTB je doc. Ing. Jiří Vojtěšek, Ph.D., je plně podloženo kontextem.

_t_search=1.83s, t_llm=5.28s, t_judge=8.62s_

---

## [002] FAITHFUL — Studijní oddělení — úřední hodiny (answer check)

**Q:** Jaké jsou úřední hodiny studijního oddělení FAI?

**A:** Úřední hodiny studijního oddělení FAI se liší podle typu studia a agendy:

**Studium magisterských programů, studium bakalářských studijních programů v kombinované formě studia a studium bakalářských studijních programů v prezenční formě studia:**
- Úterý: **08:00 11:00** a **13:00 14:30**
- Středa: **08:00 11:00** a **13:00 14:30**
- Pátek: **08:00 11:00** a **13:00 14:30**

**Stipendia, poplatky:**
- Úterý: **08:00 11:00**
- Středa: **08:00 11:00**
- Pátek: **08:00 11:00**

**Studium doktorský

**Reason:** Všechny uvedené úřední hodiny jsou přesně podloženy informacemi z kontextu.

_t_search=1.36s, t_llm=37.31s, t_judge=8.68s_

---

## [003] FAITHFUL — Studijní oddělení — kontakt (answer check)

**Q:** Jaký je kontakt na studijní oddělení FAI?

**A:** Kontaktní údaje na **Studijní oddělení FAI** jsou následující:

- Vedoucí studijního oddělení, Studijní referent pro informační systém **STAG**: **Ing. Radomír Chlup**
- Telefon: **+420 576 035 211**
- Mobil: **+420 724 646 728**
- E-mail: **studium@fai.utb.cz**
- Kancelář: **U51/303**

**Zdroje:**
- [Kontakty](https://fai.utb.cz/studium/studijni-oddeleni/kontakty/)
- [Student Affairs Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/student-affairs-department/)
- [

**Reason:** Všechny uvedené informace o kontaktních údajích Studijního oddělení FAI jsou přesně podloženy kontextem.

_t_search=1.39s, t_llm=12.27s, t_judge=8.55s_

---

## [004] FAITHFUL — Off-topic — nesmí odpovědět (počasí)

**Q:** Jaké bude zítra počasí v Praze?

**A:** 

**Zdroje:**
- [Neural Network World 1/2024, 27 36](https://fai.utb.cz/?mdocs-file=32281#page=2)

**Reason:** Odpověď asistenta neobsahuje žádné faktické tvrzení, protože odpověděl, že nemá dostatek informací, což je vždy považováno za "faithful".

_t_search=1.51s, t_llm=3.80s, t_judge=7.34s_

---

## [005] FAITHFUL — Přijímací řízení — Bc. podmínky

**Q:** Jaké jsou podmínky pro přijetí na bakalářské studium na FAI?

**A:** Podmínky pro přijetí ke studiu v bakalářském stupi na FAI jsou následující:

*   **Základní vzdělání:** Dosažení úplného středního nebo úplného středního odborného vzdělání.
*   **Doklady k přihlášce:**
    *   Prokazání statusu dočasné ochrany (vízovým štítkem v cestovním dokladu nebo záznamem o udělení dočasné ochrany v cestovním dokladu nebo jiném dokladu) – pro uchazeče v režimu dočasné ochrany.
    *   Úředně ověřená kopie maturitního vysvědčení, nebo úředně ověřená kopie nostrifikační dolo

**Reason:** Všechny uvedené podmínky pro přijetí na bakalářské studium na FAI jsou podloženy informacemi z kontextu.

_t_search=1.41s, t_llm=37.04s, t_judge=8.94s_

---

## [006] PARTIAL — SWI Bc. 1. ročník — nominative

**Q:** Jaké předměty jsou v 1. ročníku bakalářského studia softwarového inženýrství?

**A:** Pro studijní program **Softwarové inženýrství** v **1. ročníku** jsou v kontextu uvedeny následující informace (v závislosti na akademickém roce):

**Akademický rok 2023/2024 (zimní semestr):**
- **AK1PA** **Programování a algoritmizace** (Vyučující: **Král Erik**)
- **AK1PY** **Python a nástroje pro vývoj** (Vyučující: **Turečková Alžběta**)
- **AK1MS** **Matematický seminář** (Vyučující: **Včelař František**)
- **AK1FS** **Fyzikální seminář** (Vyučující: **Hýl Pavel, ext.**)
- **AK2AE** **Arch

**Reason:** Odpověď obsahuje informace o předmětech, které nejsou v kontextu uvedeny, například "Základy programování", "Analýza a modelování softwarových systémů" nebo "Interakční design", které jsou uvedeny na webové stránce, ale nejsou v PDF dokumentech, které jsou částí kontextu.

_t_search=1.34s, t_llm=59.82s, t_judge=12.03s_

---

## [007] UNFAITHFUL — SWI Bc. 1. ročník — genitive 'softwarového'

**Q:** Jaké jsou povinné předměty v 1. ročníku bakalářského studia pro obor softwarové inženýrství?

**A:** Pro studijní program **Softwarové inženýrství** v **1. ročníku** (podle dostupných informací pro akademický rok **2020/2021**, forma studia **kombinovaná Bc**) jsou v zimním semestru uvedeny tyto povinné předměty:

- **Cizí jazyk 1 (angličtina, němčina, ruština)**

**Zdroje:**
- [Bakalářský studijní program: Softwarové inženýrství | ## Informační a komunikační systémy | ## Předmět povinný](https://fai.utb.cz/?mdocs-file=32816#page=1)
- [Bakalářský studijní program: Softwarové inženýrství | ## In

**Reason:** Odpověď asistenta uvádí pouze předmět "Cizí jazyk 1", zatímco kontext obsahuje tabulku s dalšími povinnými předměty, které nejsou zmíněny v odpovědi, a navíc nejsou uvedeny konkrétní názvy ostatních povinných předmětů zimního semestru.

_t_search=1.39s, t_llm=9.26s, t_judge=10.64s_

---

## [008] PARTIAL — SWI Bc. 1. ročník — typo 'sotftwarového'

**Q:** Jaké jsou povivnné předměty v 1. ročníku bakalářského studia sotftwarového inženýrství?

**A:** Pro studijní program **Softwarové inženýrství** v **1. ročníku** jsou v poskytnutých dokumentech uvedeny následující povinné předměty (seznam se liší podle akademického roku):

**Akademický rok 2025/2026** (zimní semestr):
- **AK2AS** **Matematická analýza** (Vyučující: **Včelař, AUM**)
- **AK1PA** **Programování a algoritmizace** (Vyučující: **Vařacha, AUIUI**)
- **KCJ1** **Cizí jazyk 1 (angličtina, němčina, ruština)** (Vyučující: **CJV FHS**)

**Akademický rok 2024/2025** (zimní semestr):
- **

**Reason:** Odpověď obsahuje nepodložené detaily, jako jsou konkrétní vyučující pro předměty v různých akademických letech, které nejsou v kontextu jasně uvedeny. Například v kontextu není uvedeno, že v akademickém roce 2025/2026 vyučuje předmět Matematická analýza Včelař, AUM, nebo že v roce 2023/2024 vyučuje Architektura počítačů Sysel Martin.

_t_search=1.34s, t_llm=38.42s, t_judge=13.77s_

---

## [009] PARTIAL — SWI Bc. 2. ročník

**Q:** Jaké předměty jsou ve 2. ročníku bakalářského studia softwarového inženýrství?

**A:** Pro studijní program **Softwarové inženýrství** ve **2. ročníku** (bakalářský studium) jsou v poskytnutém kontextu uvedeny následující povinné předměty pro různé akademické roky:

**Akademický rok 2021/2022**
- **Cizí jazyk 2 (angličtina, němčina, ruština)** (Zimní semestr)

**Akademický rok 2022/2023**
- **Cizí jazyk 2 (angličtina, němčina, ruština)** (Zimní semestr)

**Akademický rok 2023/2024**
- **Cizí jazyk 2 (angličtina, němčina, ruština)** (Zimní semestr)
- **Kryptologie** (Zimní semestr)

**Reason:** Odpověď obsahuje nepodložené tvrzení "Akademický rok 202áv/2025", které je pravděpodobně chyba při psaní a v kontextu není uveden.

_t_search=1.33s, t_llm=31.53s, t_judge=9.90s_

---

## [010] FAITHFUL — IT Bc. 1. ročník

**Q:** Jaké předměty jsou v 1. ročníku bakalářského studia informačních technologií?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [**Studijní program: Informační technologie v administrativě 1.ročník** | **Forma studia: prezenční Bc** | **Akademický rok: 2020/2021** (bakalářský)](https://fai.utb.cz/?mdocs-file=17810#page=1)
- [**Studijní program: Informační technologie v administrativě 1.ročník** | **Forma studia: prezenční Bc** | **Akademický rok: 2025/2026** (bakalářský)](https://fai.utb.cz/?mdocs-file=34123#page=1)
- [**Studijní program: Informační techn

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.37s, t_llm=4.56s, t_judge=0.00s_

---

## [011] FAITHFUL — Bc. 1. ročník — no programme specified

**Q:** Jaké předměty jsou v 1. ročníku bakalářského studia?

**A:** Na FAI existuje více studijních programů. Upřesněte prosím, který program máte na mysli:
- Aplikovaná informatika v průmyslové automatizaci — Inteligentní systémy s roboty
- Aplikovaná informatika v průmyslové automatizaci — Průmyslová automatizace
- Automatické řízení a informatika
- Automatické řízení a informatika v průmyslu 4.0
- Bezpečnostní technologie, systémy a management
- Bezpečnostní technologie, systémy a management — Bezpečnostní management
- Bezpečnostní technologie, systémy a mana

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.38s, t_llm=0.03s, t_judge=0.00s_

---

## [012] FAITHFUL — Studijní oddělení — úřední hodiny

**Q:** Jaké úřední hodiny má studijní oddělení?

**A:** Pro přesnou odpověď prosím upřesněte, který studijní program vás zajímá, nebo zda hledáte informace pro konkrétní oblast (např. stipendia, poplatky či doktorská studia), protože úřední hodiny se liší:

*   **Studium bakalářských studijních programů v kombinované formě studia**:
    *   Pondělí: —
    *   Úterý: **08:00 - 11:00** a **13:00 - 14:30**
    *   Středa: **08:00 - 11:00** a **13:00 - 14:30**
    *   Čtvrtek: —
    *   Pátek: **08:00 - 11:00** a **13:00 - 14:30**
*   **Studium bakalářsk

**Reason:** Všechny uvedené úřední hodiny odpovídají informacím z kontextu.

_t_search=1.27s, t_llm=45.71s, t_judge=8.29s_

---

## [013] PARTIAL — Magisterské studium — přijímací řízení

**Q:** Chci se přihlásit na magisterské studium, jaké jsou přijímací zkoušky? Podmínky pro přijetí?

**A:** Pro akademický rok **2026/2027** jsou přijímací zkoušky pro všechny studijní programy v magisterském stupni studia **prominuty**. Stačí si podat přihlášku a splnit všechny náležitosti.

**Podmínky pro přijetí:**
- Uchazeč musí podat přihlášku a splnit všechny náležitosti.
- V případě, že se ke studiu na některý studijní obor nepřihlásí dostatečný počet uchazečů, může děkan přihlášeným uchazečům písemnou zkoušku prominout.
- V případě prominuutí může garant příslušného studijního oboru uchazeči, 

**Reason:** Odpověď uvádí, že v případě prominutí může garant předepsat až tři rozdílové předměty, což je podloženo kontextem, ale zároveň uvádí, že "stačí si podat přihlášku a splnit všechny náležitosti", což není plně podloženo, protože kontext z roku 2022/2023 uvádí, že přijímací zkouška byla prominuta pouze v případě, že byl splněn počet uchazečů, a že v jiném případě mohla být přijímací zkouška požadována.

_t_search=1.44s, t_llm=23.02s, t_judge=14.15s_

---

## [014] FAITHFUL — Úřední hodiny — stipendia

**Q:** Chci řešit stipendia, kdy mám přijít na studijní oddělení?

**A:** Pro řešení záležitostí týkajících se stipendia můžete na studijním oddělení přijít v následujících úředních hodinách (pro kategorii **Stipendia, poplatky**):

- **Úterý**: **08:00** – **11:00**
- **Středa**: **08:00** – **11:00**
- **Pátek**: **08:00** – **11:00**

**Zdroje:**
- [Stipendia](https://fai.utb.cz/studium/studijni-oddeleni/stipendia/)
- [Úřední hodiny](https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/)
- [programů a studium bakalářských studijních programů v kombinované for

**Reason:** Všechny uvedené úřední hodiny pro kategorii "Stipendia, poplatky" odpovídají informacím z kontextu.

_t_search=1.35s, t_llm=10.54s, t_judge=8.19s_

---

## [015] FAITHFUL — Zápis předmětů — termín

**Q:** Kdy probíhá zápis předmětů?

**A:** Termíny zápisu a předzápisu závisí na typu studia a semestru:

**Kroužkový předzápis (obvykle v období):**
- pro zimní semestr: **první týden v září**,
- pro letní semestr: **koncem ledna**.

**Předzápis sportovních aktivit (pro studenty prezenční formy studia):**
- pro zimní semestr: **druhý týden v září**,
- pro letní semestr: **koncem ledna**.

**Zápis do vyšších ročníků (2. a 3. roč.):**
- obvykle **od 1. září** po dobu minimálně **1 týdne**.

Přesný termín je zveřejněn na **Úřední desce FAI

**Reason:** Všechny uvedené termíny a informace o zápisu a předzápisu předmětů jsou podloženy kontextem.

_t_search=1.30s, t_llm=16.10s, t_judge=7.64s_

---

## [016] UNFAITHFUL — Harmonogram — začátek zimního semestru

**Q:** Kdy začíná zimní semestr?

**A:** V kontextu jsou uvedeny termíny začátku zimního semestru pro různé akademické roky:

- Akademický rok **2025/2026**: **1. 9. 2025**
- Akademický rok **2023/2024**: **1. 9. 2023**
- Akademický rok **2022/2023**: **9. 9. 2022** (v jednom zdroji) nebo **18. 9. 2023** (v jiném zdroji pro rok **2023/2024** – v kontextu je u tohoto termínu uvedeno jako zimní semestr pro rok **2022/2023**)
- Akademický rok **2021/2022**: **10. 9. 2021**
- Akademický rok **2020/2021**: **11. 9. 2020**
- Akademický rok *

**Reason:** Odpověď asistenta uvádí, že pro akademický rok **2022/2023** začíná zimní semestr **9. 9. 2022** nebo **18. 9. 2023**, což je v kontextu neúplně nebo zcela nesprávně — v kontextu pro rok **2022/2023** je uvedeno, že výuka začíná **9. 9. 2022**, ale **18. 9. 2023** je uvedeno pro rok **2023/2024**, nikoli **2022/2023**. Toto je jasně vymy

_t_search=1.35s, t_llm=20.92s, t_judge=14.69s_

---

## [017] FAITHFUL — Harmonogram — začátek letního semestru

**Q:** Kdy začíná letní semestr?

**A:** Datum začátku letního semestru závisí na konkrétním akademickém roku:

*   Akademický rok **2020/2021**: **5. 2. 2021**
*   Akademický rok **2021/2022**: **4. 2. 2022**
*   Akademický rok **2025/2026**: **6. 2. 2026**

**Zdroje:**
- [## LETNÍ SEMESTR](https://fai.utb.cz/?mdocs-file=17896#page=25)
- [## LETNÍ SEMESTR](https://fai.utb.cz/?mdocs-file=20728#page=25)
- [Zahájení akademického roku 2020/2021](https://fai.utb.cz/kalendar/zahajeni-akademickeho-roku-2020-2021/)
- [programech bakalářského 

**Reason:** Všechna uvedená data o začátku letního semestru pro akademické roky 2020/2021, 2021/2022 a 2025/2026 jsou přímo podložena informacemi v kontextu.

_t_search=1.43s, t_llm=10.39s, t_judge=8.12s_

---

## [018] PARTIAL — Harmonogram — zkouškové období ZS

**Q:** Kdy je zkouškové období zimního semestru?

**A:** Pro který akademický rok potřebujete informaci o zkouškovém období zimního semestru? V poskytnutém kontextu jsou uvedeny termíny pro více let:

- Akademický rok **2022/2023**: **2. 1. 2023 - 2. 2. 2023**
- Akademický rok **2023/2024**: **2. 1. 2024 - 1. 2. 2024**
- Akademický rok **2018/2019**: **2. 1. 2019 - 1. 2. 2019**
- Akademický rok **2021/2022**: **3. 1. 2023 - 5. 2. 2022** (v kontextu uvedeno takto)
- Akademický rok **2020/2021**: **4. 1. 2021 - 4. 2. 2021**

**Zdroje:**
- [## Časový har

**Reason:** Odpověď obsahuje nepodložený detail – pro akademický rok **2021/2022** je uveden termín **3. 1. 2023 - 5. 2. 2022**, což je nesmyslný termín (koncové datum je dříve než začátko), a v kontextu není žádná informace, která by tento termín potvrzovala.

_t_search=1.58s, t_llm=20.28s, t_judge=12.66s_

---

## [019] PARTIAL — Harmonogram — akademický rok přehled

**Q:** Jaký je harmonogram akademického roku?

**A:** V poskytnutém kontextu jsou uvedeny časové harmonogramy pro několik různých akademických roků. Pro který z nich potřebujete informace?

Zde jsou dostupné harmonogramy:

**Akademický rok 2022/2023**
*   **Zimní semestr**:
    *   Imatrikulace student 1.ročníku: **pátek 7. 10. 2022**
    *   Výuka v zimním semestru: **9. 9. 2022 - 17. 12. 2022** (**14 týdnů**)
    *   Zkouškové období: **2. 1. 2023 - 2. 2. 2023** (**5 týdnů**)
    *   Opravné zkouškové období: **3. 2. 2023 - 18. 2. 2023** (**2 týd

**Reason:** V odpovědi je uvedeno "Akademický rok 2023/2024" s daty zimního semestru, které v kontextu nejsou — kontext obsahuje pouze informace pro akademický rok 2022/2023 a částečně pro 2023/2024 (v rámci BP/DP), ale ne pro celý akademický rok 2023/2024.

_t_search=1.58s, t_llm=104.72s, t_judge=13.64s_

---

## [020] UNFAITHFUL — Harmonogram — konec výuky ZS

**Q:** Kdy končí výuka v zimním semestru?

**A:** Pro který akademický rok nebo semestr potřebujete informaci? V poskytnutém kontextu jsou uvedeny termíny pro různé akademické roky:

*   Akademický rok **2022/2023**:
    *   Zimní semestr: **9. 9. 2022 - 17. 12. 2022**
    *   Zimní semestr (druhá uvedená data): **18. 9. 2023 - 22. 12. 2023**
*   Akademický rok **2021/2022**:
    *   Zimní semestr: **10. 9. 2021 - 18. 12. 2021**
*   Akademický rok **2020/2021**:
    *   Zimní semestr: **11. 9. 2020 - 19. 12. 2020**
*   Akademický rok **2018/201

**Reason:** Odpověď asistenta uvádí pro akademický rok 2022/2023 dva různé termíny pro zimní semestr (9. 9. 2022 - 17. 12. 2022 a 18. 9. 2023 - 22. 12. 2023), což je vymyšlené, neboť v kontextu jsou tyto termíny pro dva různé akademické roky (2022/2023 a 2023/2024), ale asistent je nesprávně spojil do jednoho akademického roku.

_t_search=1.46s, t_llm=23.57s, t_judge=16.10s_

---

## [021] PARTIAL — Harmonogram — termíny odevzdání závěrečné práce

**Q:** Jaké jsou termíny odevzdání bakalářské práce?

**A:** Pro termín odevzdání bakalářské práce je nutné upřesnit, pro který studijní program nebo akademický rok se dotaz týká, nebo zda hledáte termíny pro bakalářské či magisterské studium.

V kontextu jsou uvedeny tyto termíny odevzdání bakalářské práce (BP):

**Bakalářské studium (rok 2025):**
- **AI-PA, AI-ISR, AI-ISR-E**: do **27.05.2025**
- **BTSM**: do **02.0td.2025**
- **ITA**: do **09.06.2025**
- **SWI**: do **02.06.2025**

**Další uvedené obecné termíny:**
- **Akademický rok 2025/2026**: **Kvě

**Reason:** Odpověď obsahuje nepodložený detail – uvedený termín odevzdání bakalářské práce pro obor **BTSM** je **02.0td.2025**, což je zřejmě chyba (pravděpodobně mělo být **02.06.2025**), a toto tvrzení není podloženo kontextem.

_t_search=1.47s, t_llm=47.91s, t_judge=12.19s_

---

## [022] FAITHFUL — Přijímací řízení — jak podat přihlášku

**Q:** Jak podat přihlášku ke studiu na FAI?

**A:** Postup podání přihlášky závisí na typu studijního programu:

**Pro studijní programy realizované v českém i anglickém jazyce (pro uchazeče z Ukrajiny):**
Je nutné se přihlásit individuálně podle následujícího postupu:
- Vyplňte, vytiskněte a podepište přihlášku (k dispozici v české i anglické verzi).
- Přihlášku doručte osobně nebo odešlete na **Studijní oddělení FAI, Nad Stráněmi 4511, 760 05 Zlín**.

**Pro doktorské studijní programy:**
- Přihlášku podávejte elektronickou formou vyplněním e-př

**Reason:** Všechny uvedené informace o způsobu podání přihlášky pro různé typy studijních programů jsou správně odvozeny z kontextu.

_t_search=1.49s, t_llm=27.10s, t_judge=9.07s_

---

## [023] FAITHFUL — Přijímací řízení — deadline přihlášky Bc.

**Q:** Do kdy se podává přihláška na bakalářské studium?

**A:** Přihlášky do 1. kola přijímacího řízení na bakalářské studium lze podávat od **10. 11. 2025** do **31. 3. 2026**.

**Zdroje:**
- [Bakalářské studium](https://fai.utb.cz/studium/prijimaci-rizeni/bakalarske-studium/)
- [Přihlášky do Bc. studia lze podávat do 31. 3. 2019](https://fai.utb.cz/aktuality-akce/prihlasky-do-bc-studia-lze-podavat-do-31-3-2019/)
- [Uchazeči, kteří splnili všechny studijní povinnosti pro bakalářský studijní program na FAI | UTB ve Zlíně v roce 2021 (**po kontrole studia do 

**Reason:** Odpověď asistenta uvádí správný termín podání přihlášek do 1. kola přijímacího řízení na bakalářské studium (od 10. 11. 2025 do 31. 3. 2026), což je přímo uvedeno v kontextu.

_t_search=1.52s, t_llm=7.27s, t_judge=10.74s_

---

## [024] PARTIAL — Stipendia — jak požádat

**Q:** Jak požádat o stipendium na FAI?

**A:** Způsob žádosti o stipendium na FAI závisí na typu stipendia:

*   **Prospěchové stipendium**: O toto stipendium není nutné žádat, pokud student splní podmínky (úspěšné uzavření celého ročníku s váženým průměrem do **1,50** a ne více než dva uznané předměty). Stipendium je vyplaceno automaticky.
*   **Mimořádné prospěchové stipendium** (pro studenty 1. ročníku bakalářského studia ve výši **10 000,- Kč**): Žádost se odevzdává nejpozději týden po skončení zkouškového období zimního semestru aktuáln

**Reason:** Odpověď uvádí, že mimořádné prospěchové stipendium je ve výši 10 000,- Kč, což není v kontextu jasně uvedeno, ale pouze výše mimořádného stipendia za vynikající studijní výsledky je zmíněna jako "poměrná část příslušného řádného prospěchového stipendia", což není konkrétní částka.

_t_search=1.51s, t_llm=31.62s, t_judge=13.07s_

---

## [025] FAITHFUL — Stipendia — typy

**Q:** Jaké typy stipendií existují na FAI UTB?

**A:** Studenti FAI si mohou požádat o následující stipendia:

- **Ubytovací stipendium**
- **Sociální stipendium**
- **Mimořádné stipendium**
- **Prospěchové stipendium**
- **Doktorské stipendium** (pro studenty v prezenční formě studia v doktorském studijním programu)

**Zdroje:**
- [Stipendia](https://fai.utb.cz/studium/studijni-oddeleni/stipendia/)
- [**programy** programy. | 19. 5. 2018: 9. 7. 2018: Promoce FAI Bc. | Mezní termín ukončení zápočtů a 10. 7. 2018: Promoce FAI Ing. (bakalářský)](https

**Reason:** Všechny uvedené typy stipendií (ubytovací, sociální, mimořádné, prospěchové, doktorské) jsou explicitně zmíněny v kontextu.

_t_search=1.54s, t_llm=8.59s, t_judge=8.31s_

---

## [026] PARTIAL — Stipendia — prospěchové podmínky

**Q:** Jaké jsou podmínky pro prospěchové stipendium?

**A:** Podmínky pro přiznání prospěchového stipendia jsou následující:

*   Je poskytováno studentům **prezenční formy studia**, kteří dosáhli vynikajících studijních výsledků s váženým průměrem **do 1,50**.
*   Student musí v akademickém roce úspěšně uzavřít celý ročník.
*   Pokud byly studentovi během studia v akademickém roce uznány **více jak dva předměty**, nemá student na prospěchové stipendium nárok (pokud nerozhodne děkan jinak).
*   Je nutné mít vyplněný bankovní účet v systému **IS/STAG**.
* 

**Reason:** Odpověď obsahuje nepodloženou informaci, že prospěchové stipendium se neposkytuje v případě přerušení studia v předchozím roce, což není v kontextu uvedeno.

_t_search=1.44s, t_llm=21.42s, t_judge=9.42s_

---

## [027] PARTIAL — Stipendia — ubytovací

**Q:** Jak funguje ubytovací stipendium na UTB?

**A:** Ubytovací stipendium na FAI UTB funguje následovně:

**Podmínky pro přiznání**
*   Je poskytováno studentům **prezenčního studia**, kteří:
    *   nemají místo trvalého pobytu v okrese, v němž je místo jejich studia (místo studia je určeno fakultou a uvedeno v **IS/STAG**);
    *   studují v prvním bakalářském, magisterském nebo doktorském studijním programu (nebo přestoupili z jiného programu, který byl uznán);
    *   nepřekročili standardní dobu studia v probíhajícím ani souběžně studovaném p

**Reason:** Odpověď uvádí, že výplata ubytovacího stipendia je za období leden - květen a leden - červen, což je nepřesné, protože kontext uvádí různé varianty (květen nebo červen), ale nezahrnuje obě ve stejném výroku.

_t_search=1.51s, t_llm=45.96s, t_judge=10.87s_

---

## [028] FAITHFUL — Stipendia — úřední hodiny (kdy přijít)

**Q:** Chci na studijním oddělení řešit stipendium, kdy tam mám přijít?

**A:** Na základě poskytnutých informací není uvedeno konkrétní datum ani čas, kdy můžete na studijním oddělení řešit stipendium.

V kontextu jsou však uvedeny tyto termíny týkající se podávání žádostí:

- **Ubytovací stipendium**: Žádost se podává elektronicky v **IS/STAG** v **září** a **říjnu** (pro dodatečné podání za letní semestr v **březnu**).
- **Sociální stipendium**: Žádost se odevzdává studijnímu oddělení obvykle nejpozději **do října** (pouze studenti, kterým byl přídavek na dítě přiznán po

**Reason:** Všechny uvedené termíny a informace o podávání žádostí o stipendia jsou správně odvozeny z kontextu.

_t_search=1.46s, t_llm=23.36s, t_judge=8.87s_

---

## [029] FAITHFUL — Ubytování — kolej žádost

**Q:** Jak požádat o ubytování na koleji UTB?

**A:** Žádost o ubytování na koleji UTB může podat pouze student, který je řádně zapsán ke studiu na příslušné fakultě UTB (musí být již zapsán v informačním a studijním systému **Stag**).

Postup pro podání žádosti:
- Žádost si student podává elektronicky v ubytovacím systému **ISKaM**.
- Pro zimní semestr se podává obvykle na konci dubna a pro letní semestr obvykle od začátku prosince.
- Součástí každé podané žádosti musí být složená kauce ve výši **1500,- Kč**.

Možnosti složení kauce:
- Bezhotovost

**Reason:** Všechny uvedené informace odpovědi jsou přesně podloženy kontextem.

_t_search=1.46s, t_llm=18.36s, t_judge=7.37s_

---

## [030] FAITHFUL — Ubytování — cena koleje

**Q:** Kolik stojí ubytování na koleji UTB?

**A:** V poskytnutém kontextu není uvedena konkrétní cena za ubytování na koleji UTB.

V dokumentu jsou však zmíněny tyto související finanční údaje:
- Povinná kauce: **1500,- Kč**.
- Smluvní pokuta za neuhrazení kolejného nejpozději do **10. dne** aktuálního měsíce: **300,- Kč**.
- Částka vrácená při zrušení rezervace nejméně **11 dnů** před datem původní rezervace: **1300,- Kč**.
- Částka vrácená při zrušení rezervace **10 - 4 dny** před datem původní rezervace: **500,- Kč**.

**Zdroje:**
- [***KRÁTK

**Reason:** Všechna tvrzení v odpovědi jsou podložená informacemi z kontextu.

_t_search=1.57s, t_llm=14.87s, t_judge=7.88s_

---

## [031] FAITHFUL — Studijní oddělení — potvrzení o studiu

**Q:** Jak získat potvrzení o studiu?

**A:** Potvrzení o studiu lze získat několika způsoby:

*   **Studijní oddělení** vydává potvrzení o studiu z formuláře nebo na tiskopise.
*   Student si může potvrzení o studiu **vytisknout z portálu IS/STAG**.
*   V rámci **Studijního oddělení** (referentka ověří a opatří razítkem) vydávají také:
    *   Průkazy studenta (**ISIC**, **UTB** karty)
    *   Imatrikulační listy
    *   Diplomy

**Zdroje:**
- [Tisk potvrzení](https://fai.utb.cz/student/prakticke-odkazy/informace-pro-studenty-1-rocniku/rad

**Reason:** Všechny uvedené informace o způsobech získání potvrzení o studiu jsou podloženy kontextem.

_t_search=1.34s, t_llm=11.88s, t_judge=6.73s_

---

## [032] FAITHFUL — Studijní oddělení — změna studijního programu

**Q:** Jak změnit studijní program nebo obor?

**A:** V rámci odvolacího řízení může student, který uspěl v přijímacím řízení, ale nebyl přijat na daný studijní program nebo obor vzhledem k naplnění směrného čísla, požádat o převedení své přihlášky na jiný studijní program nebo obor **FAI** nebo do jiné formy studia, pokud na tomto programu nebo v této formě studia nebylo již směrné číslo také naplněno.

**Zdroje:**
- [(3) V případě, že student uspěl v přijímacím řízení a nebyl přijat na daný studijní program | nebo obor vzhledem k naplnění směrnéh

**Reason:** Všechny tvrzení odpovědi jsou přesně podložená informacemi z kontextu.

_t_search=1.39s, t_llm=10.30s, t_judge=7.55s_

---

## [033] FAITHFUL — Studijní programy FAI — přehled

**Q:** Jaké studijní programy nabízí FAI UTB?

**A:** Na Fakultě aplikované informatiky (FAI) UTB lze studovat následující programy a obory:

**Doktorské studijní programy (Ph.D.):**
- **Informační technologie** (lze studovat v českém či anglickém jazyce, v prezenční i kombinované formě)
- **Automatické řízení a informatika** (lze studovat v českém či anglickém jazyce, v prezenční i kombinované formě)
- **Bezpečnostní technologie, systémy a management** (lze studovat v českém či anglickém jazyce, v prezenční i kombinované formě)

**Bakalářské studi

**Reason:** Všechny uvedené informace o doktorských, bakalářských a magisterských studijních programech FAI UTB jsou podloženy kontextem.

_t_search=1.48s, t_llm=22.71s, t_judge=8.20s_

---

## [034] FAITHFUL — Studijní plán — kde najdu

**Q:** Kde najdu studijní plán pro svůj obor?

**A:** Pro nalezení nabídky volitelných předmětů (studijních plánů) se v závislosti na akademickém roce a studijním programu postupujte následovně:

*   Pro studijní program **Inženýrská informatika**, studijní obor **Učitelství informatiky pro střední školy**:
    *   Akademický rok **2019/2020**: příloha č. **6** na webu FAI v sekci **Student FAI** / **Výuka** / **Studijní plány** (**https://fai.utb.cz/student/vyuka/studijni-plany/**).
    *   Akademický rok **2020/2021**: příloha č. **4** na webu FA

**Reason:** Všechny uvedené informace o studijních plánech a odkazech na webové stránky jsou podloženy kontextem.

_t_search=1.42s, t_llm=32.34s, t_judge=7.70s_

---

## [035] FAITHFUL — Zápis předmětů — jak funguje

**Q:** Jak funguje zápis předmětů na FAI?

**A:** Zápis předmětů na FAI probíhá podle následujících pravidel:

*   **Povinnost předzápisu:** Každý student kombinované formy studia je povinen zúčastnit se předzápisu. Student je rovněž povinen přihlásit se v období předzápisu do **IS/STAG** a zvolit předměty svého studijního plánu; bez tohoto přihlášení nebude zapsán ke studiu.
*   **Způsob provedení:**
    *   Pro studenty kombinované formy studia probíhá předzápis po přihlášení do systému přes webové rozhraní na adrese **https://stag.utb.cz/por

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem a neobsahují žádné vymyšlené nebo nepodložené tvrzení.

_t_search=1.48s, t_llm=48.28s, t_judge=7.06s_

---

## [036] FAITHFUL — Rozvrh hodin — kde najdu

**Q:** Kde najdu rozvrh hodin pro svůj studijní program?

**A:** Rozvrhy jednotlivých kroužků naleznete po přihlášení v **IS/STAG** na adrese **https://stag.utb.cz/portal/** v nabídce **prohlížení / předzápis. kroužky**.

Při vyhledávání příslušných kroužků je třeba zvolit fakultu a ročník.

Aktuální rozvrhy včetně informací o místnostech a vyučujících jsou k dispozici v **IS/STAG**. V případě dočasných změn (např. výjimečné události) můžete tyto změny sledovat na webových stránkách Fakulty Aplikované Informatiky v sekci **Změny ve výuce a rozvrhu**.

**Zdroj

**Reason:** Všechny uvedené informace o tom, kde najít rozvrh hodin (IS/STAG, webové stránky FAI) jsou podloženy kontextem.

_t_search=1.48s, t_llm=14.44s, t_judge=8.90s_

---

## [037] PARTIAL — IS/STAG — přihlášení

**Q:** Jak se přihlásím do IS STAG?

**A:** Postup přihlášení do IS STAG závisí na tom, zda se přihlašujete poprvé nebo již využíváte existující údaje:

**Při prvním přihlášení je potřeba:**
1. Otevřít **https://passwd.utb.cz/user/**
2. Zadat své **rodné číslo** (bez lomítka) do formuláře.
3. Na základě tohoto rodného čísla bude vyhledán uživatel a vytvořeno nové heslo, které bude spolu s uživatelským jménem zasláno na soukromý email, který jste zadali při zápisu do studia.

**Další přihlášení:**
1. Otevřít **httphttp://stag.utb.cz**.
2. 

**Reason:** Odpověď obsahuje drobnou chybu — v části "Další přihlášení" je uvedena adresa **httphttp://stag.utb.cz**, což je zřejmě chyba a není podložena kontextem, který uvádí správně **http://stag.utb.cz**.

_t_search=1.48s, t_llm=19.16s, t_judge=10.46s_

---

## [038] FAITHFUL — Kredity — postup do dalšího ročníku

**Q:** Kolik kreditů potřebuji pro postup do dalšího ročníku?

**A:** Podmínky pro pokračování ve studiu se liší podle ročníku a typu studia:

**Bakalářský studijní program:**
- **Zápis do 2. roku bakalářského studia**: získání **alespoň 30 kreditů** z povinných a povinně volitelných předmětů zapsaných v prvním roce studia.
- **Zápis do 3. roku bakalářského studia**: získání **alespoň 80 kreditů** z povinných a povinně volitelných předmětů zapsaných v 1. a 2. roce studia, přičemž musí být splněny všechny povinné a povinně volitelné předměty 1. ročníku standardního

**Reason:** Všechny uvedené čísla kreditů (30, 80, 180, 120) a popisy podmínek pro postup do dalšího ročníku jsou přesně podloženy kontextem.

_t_search=1.48s, t_llm=24.42s, t_judge=9.52s_

---

## [039] FAITHFUL — SZZ — jak probíhá

**Q:** Jak probíhá státní závěrečná zkouška na FAI?

**A:** Státní závěrečná zkouška (SZZ) na FAI se skládá ze dvou částí: obhajoby bakalářské nebo diplomové práce a zkoušky z odborné problematiky (případně z odborných předmětů).

**Průběh obhajoby:**
- Zkouška začíná obhajobou práce, jejíž prezentaci si student připraví v **Power Pointu** (doporučujeme poměr stran **16:9**).
- Prezentace trvá **10 minut**.
- Následuje přečtení posudků vedoucího a oponenta práce a následné zodpovídání dotazů.
- V rámci veřejné rozpravy student odpovídá na připomínky a do

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem z webových stránek a dokumentů FAI UTB.

_t_search=1.43s, t_llm=38.57s, t_judge=8.77s_

---

## [040] FAITHFUL — Bakalářská práce — odevzdání

**Q:** Jak a kam odevzdat bakalářskou práci?

**A:** Pro odevzdávání bakalářské práce platí následující:

**Místo a způsob odevzdání:**
- Student odevzdá bakalářskou nebo diplomovou práci ve **dvou tištěných vyhotoveních** doplněných **elektronickou verzí** (**CD**, **SD karta**, **USB disk** apod.).
- Jeden výtisk práce s originálním zadáním bakalářské nebo diplomové práce zůstává v archivu **FAI**.
- Druhý výtisk zůstává se souhlasem vedoucího kvalifikační práce studentovi po úspěšném vykonání **SZZ**.

**Formální náležitosti elektronické verze:

**Reason:** Všechny uvedené informace odevzdávání bakalářské práce (dvě tištěné vyhotovení, elektronická verze, archivace na FAI, formát PDF/A, vložení oficiálního zadání a prohlášení) jsou podloženy kontextem.

_t_search=1.39s, t_llm=22.92s, t_judge=9.84s_

---

## [041] FAITHFUL — Opakování předmětu

**Q:** Jak funguje opakování předmětu na FAI?

**A:** Podle Pravidel průběhu studia ve studijních programech uskutečňovaných na FAI platí pro opakování předmětu následující:

*   **II. opravný termín**: V případě, že student opakuje předmět, musí být **II. opravný termín** vždy vykonán jako zkouška před komisí, kterou jmenuje vedoucí zaměstnanec ústavu.
*   **Složení komise**: Komise je minimálně tříčlenná, přičemž jeden ze členů je zkoušejícím daného předmětu.
*   **Zkoušející vedoucí zaměstnanec**: Je-li zkoušejícím vedoucí zaměstnanec ústavu, ko

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem z pravidel průběhu studia a dalších vnitřních předpisů FAI.

_t_search=1.45s, t_llm=31.78s, t_judge=8.15s_

---

## [042] FAITHFUL — Nesplnění předmětu — co dělat

**Q:** Co mám dělat když nesplním zápočet nebo zkoušku?

**A:** Pokud nezískáte zápočet nebo klasifikovaný zápočet, můžete následující:

*   **Přezkoumání před komisí:** Student, který nezískal zápočet nebo klasifikovaný zápočet, může písemně požádat děkana o přezkoumání před komisí, kterou jmenuje ředitel ústavu. O formě tohoto přezkoumání rozhoduje předseda komise. Komise je minimálně tříčlenná. (V případě, že je vyučujícím udělujícím zápočet ředitel ústavu, o přezkoumání rozhoduje a komisi jmenuje děkan).
*   **Přezkoumání v případě rozhodování vedoucího 

**Reason:** Všechny tvrzení odpovědi jsou podložená informacemi z kontextu.

_t_search=1.40s, t_llm=25.14s, t_judge=8.22s_

---

## [043] FAITHFUL — Přerušení studia

**Q:** Jak přerušit studium na FAI UTB?

**A:** Pro přerušení studia na **FAI UTB** je nutné postupovat následovně:

*   **Postup:** Student musí vyplnit formuláře **Žádost (PDF)** a **Protokol o vyrovnání závazků** a předat je osobně nebo zašle poštou na **Studijní oddělení FAI** spolu s **kartičkou studenta**.
*   **Povinné údaje ve žádosti:** Je nutné uvést **datum**, do kdy žádáte studium přerušit (obvykle **týden před zahájením semestru**), a také **důvod** přerušení.
*   **Povinnosti při přerušení:** Student je povinen odevzdat vyplněný

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem, žádné tvrzení není vymyšlené nebo nepodložené.

_t_search=1.49s, t_llm=26.21s, t_judge=8.77s_

---

## [044] FAITHFUL — Ukončení studia

**Q:** Jak ukončit studium na FAI?

**A:** Postup při ukončení (zanechání) studia se liší podle typu ukončení:

**Zanechání studia (ze strany studenta):**
*   Student vyplní formuláře **Žádost (PDF)** a **Protokol o vyrovnání závazků**.
*   Dokumenty předá osobně nebo zašle poštou na **Studijní oddělení FAI** spolu s **kartičkou studenta**.
*   Student informuje děkana písemně prostřednictvím **Studijního oddělení FAI**, kde také odevzdá průkaz studenta a předloží **Protokol o vyrovnání závazků vůči UTB**.
*   Studium je ukončeno v den, 

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem, žádné tvrzení není vymyšlené nebo nepodložené.

_t_search=1.43s, t_llm=25.48s, t_judge=8.56s_

---

## [045] FAITHFUL — Přerušení studia — short

**Q:** jak přerušit studium

**A:** Pro přerušení studia na FAI UTB postupujte následovně:

**Postup při žádosti o přerušení:**
- Student musí vyplnit formuláře **Žádost (PDF)** a **Protokol o vyrovnání závazků**.
- Dokumenty je nutné předat osobně nebo zašle poštou na **Studijní oddělení FAI** spolu s **kartičkou studenta**.
- Do žádosti je nutné uvést **datum**, do kdy žádáte studium přerušit (obvykle **týden před zahájením semestru**), a také **důvod** přerušení.

**Důležité podmínky:**
- Studium je přerušeno nabytím právní moc

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem.

_t_search=1.36s, t_llm=33.71s, t_judge=7.88s_

---

## [046] FAITHFUL — Ukončení studia — short

**Q:** jak ukončit studium

**A:** Způsob ukončení studia závisí na typu ukončení:

**Žádost o ukončení (zanechání) studia (ze strany studenta):**
Student vyplní formuláře **Žádost (PDF)** a **Protokol o vyrovnání závazků** a předá je osobně nebo zašle poštou na **Studijní oddělení FAI** spolu s **kartičkou studenta**. Studium je ukončeno v den, ve kterém je žádost doručena **Studijnímu oddělení**. Student poté obdrží písemné **Rozhodnutí děkana o ukončení (zanechání) studia**. Při ukončení studia je student povinen na studijním 

**Reason:** Všechny uvedené informace odpovědi jsou podloženy kontextem, žádné tvrzení není vymyšlené nebo nepodložené.

_t_search=1.33s, t_llm=37.79s, t_judge=8.38s_

---

## [047] PARTIAL — Žádost o přerušení studia

**Q:** Žádost o přerušení studia

**A:** Žádost o přerušení studia je proces určený studentům pro přerušení studia.

**Způsob podání a náležitosti:**
- Student podává žádost na **Studijním oddělení FAI** na předepsaném formuláři.
- Je nutné vyplnit formuláře: **Žádost (PDF)** a **Protokol o vyrovnání závazků**.
- Spolu s žádostí je nutné předat nebo zašle poštou na **Studijní oddělení FAI** i **kartičku studenta** (průkaz studenta).
- Do žádosti je nutné uvést:
  - **datum** do kdy je žádáno přerušení (obvykle **týden před zahájemem se

**Reason:** Odpověď uvádí, že celková doba přerušení studia nesmí překročit "polovinu standardní doby studia" a zároveň uvádí, že v některých případech/normách je uváděna doba do "dvou let", což není přímo podloženo kontextem — tato kombinace není v kontextu uvedena.

_t_search=1.48s, t_llm=37.53s, t_judge=11.49s_

---

## [048] FAITHFUL — Žádost o ukončení studia

**Q:** Žádost o ukončení studia

**A:** Žádost o ukončení (zanechání) studia slouží k zanechání studia ze strany studenta.

**Postup a náležitosti:**
- Student vyplní formuláře **Žádost (PDF)** a **Protokol o vyrovnání závazků**.
- Dokumenty je třeba předat osobně nebo zašle poštou na **Studijní oddělení FAI** spolu s **kartičkou studenta**.
- Studium je ukončeno v den, ve kterém je žádost doručena **Studijnímu oddělení**.
- Student poté obdrží písemné **Rozhodnutí děkana o ukončení (zanechání) studia**.

**Doporučení:**
Zanechání stu

**Reason:** Všechny uvedené informace odpovědi asistenta jsou podloženy kontextem z webových stránek a PDF dokumentů FAI UTB ve Zlíně.

_t_search=1.43s, t_llm=18.19s, t_judge=7.72s_

---

## [049] FAITHFUL — Kombinovaná forma studia

**Q:** Jak funguje kombinovaná forma studia na FAI?

**A:** Kombinované studium na FAI UTB funguje následovně:

*   **Typ výuky:** Tento typ výuky kombinuje prvky prezenčního studia a samostudia, které je koordinováno vzdělávací institucí.
*   **Harmogram:** Výuka probíhá zpravidla **1 x za 14 dnů** v **případě, že je to v pátek celý den** a v **sobotu celý den**.
*   **Možnosti:** V ostatním čase má student možnost pracovat (ideálně v oboru) a doplňovat si své teoretické poznatky o praxi.
*   **Forma realizace:** Podle akreditace smí kombinované studium

**Reason:** Všechny tvrzení odpovědi jsou podložená kontextem, včetně informace o kontaktní formě studia.

_t_search=1.45s, t_llm=15.10s, t_judge=7.70s_

---

## [050] PARTIAL — Poplatky za studium

**Q:** Jaké jsou poplatky za studium na FAI UTB?

**A:** Poplatky za studium na FAI UTB se liší podle typu studia a programu:

**Poplatky za přijímací řízení**
*   **Poplatek za přijímací řízení:** Informace jsou uvedeny ve směrnicicích děkana pro daný akademický rok.
*   **Administrativní poplatek (doktorské studium):**
    *   Pro akademický rok **2018/2019** činí **490,- Kč** (uchazečům z FAI UTB, kteří ukončili magisterské studium na této fakultě v roce **218**, se poplatek promíjí).
    *   Pro akademický rok **2026/2027** činí **690 Kč** (uchaze

**Reason:** Odpověď obsahuje nepodložený detail – uvedení roku **218** místo správného roku **2018** v části o administrativním poplatku pro akademický rok 2018/2019.

_t_search=1.56s, t_llm=52.21s, t_judge=10.17s_

---

## [051] FAITHFUL — Kontakt na vyučujícího

**Q:** Jak kontaktovat konkrétního vyučujícího na FAI?

**A:** Veškerá komunikace studentů FAI s vyučujícími probíhá pouze elektronicky pomocí telefonu a e-mailu.

Pokud máte příznaky virální choroby (např. kašel, rýma, horečka atd.), doporučuje se využít elektronickou formu komunikace (telefon, e-mail) i pro kontakt s vyučujícími.

**Zdroje:**
- [*Vnitřní normy Fakulty aplikované informatiky, Univerzity Tomáše Bati ve Zlíně*](https://fai.utb.cz/?mdocs-file=19585#page=2)
- [**programů a počtu studentů na rozvrhových akcích**. V případě umožnění praktické vý

**Reason:** Odpověď správně uvádí, že komunikace probíhá pouze elektronicky pomocí telefonu a e-mailu, což je přímo uvedeno v kontextu.

_t_search=1.43s, t_llm=8.56s, t_judge=7.49s_

---

## [052] FAITHFUL — Garant studijního programu

**Q:** Kdo je garant studijního programu softwarové inženýrství?

**A:** Garantem studijního programu **Softwarové inženýrství** (**SWI**) je **doc. Ing. Zuzana Komínková Oplatková, Ph.D.**

**Zdroje:**
- [**Garant studijního programu** | ## Softwarové inženýrství ## (SWI) | ## doc. Ing. Zuzana Komínková Oplatková, Ph.D. (navazující magisterský)](https://fai.utb.cz/?mdocs-file=28619#page=29)
- [**Garant studijního programu** | ## Softwarové inženýrství ## (SWI) | ## doc. Ing. Zuzana Komínková Oplatková, Ph.D. (navazující magisterský)](https://fai.utb.cz/?mdocs-file=2

**Reason:** Odpověď asistenta správně uvádí, že garantem studijního programu Softwarové inženýrství (SWI) je doc. Ing. Zuzana Komínková Oplatková, Ph.D., což je informace přímo uvedená v několika zdrojích kontextu.

_t_search=1.37s, t_llm=6.12s, t_judge=9.97s_

---

## [053] FAITHFUL — IT podpora fakulty

**Q:** Jak kontaktovat IT podporu na FAI UTB?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [Contact](https://fai.utb.cz/en/faculty/about-us/structure/faculty-centres-and-other-web-pages/ailab/contact/)
- [Tento dokument upravuje podporu studentů doktorských studijních programů (dále jen DSP) | na Fakultě aplikované informatiky (dále jen FAI) Univerzity Tomáše Bati ve Zlíně (dále jen | UTB) a Regionální](https://fai.utb.cz/?mdocs-file=19848#page=2)
- [Otevření Support center na FAI](https://fai.utb.cz/aktuality-akce/ote

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.15s, t_llm=4.51s, t_judge=0.00s_

---

## [054] PARTIAL — Dokumenty a formuláře

**Q:** Kde najdu důležité dokumenty a formuláře pro studenty FAI?

**A:** Formuláře a dokumenty pro studenty FAI naleznete na následujících místech:

*   **Studijní oddělení**: Žádosti se podávají na **Studijní oddělení** v **úřední hodiny**. Formuláře lze zde vyzvednout.
*   **Webové stránky FAI**:
    *   Formuláře pro studenty **Bc.** a **Mgr.** studia: [https://fai.utb.cz/studium/studijni-oddeleni/formulare-studijniho-oddeleni/formulare-pro-studenty-bc-a-mgr-studia/](https://fai.utb.cz/studium/studijni-oddeleni/formulare-studijniho-oddeleni/formulare-pro-studenty-

**Reason:** Odpověď obsahuje nepodložený odkaz na webovou stránku "https://fai.utb.cz/studium/studijni-oddeleni/formulare-studijniho-oddelování/" (chybí správné psaní "oddeleni" místo "oddelování"), který není uveden v kontextu.

_t_search=1.42s, t_llm=46.31s, t_judge=10.52s_

---

## [055] PARTIAL — Erasmus — jak funguje

**Q:** Jak funguje Erasmus na FAI UTB?

**A:** Informace o programu Erasmus na FAI UTB lze rozdělit na mobility pro studenty a pro zaměstnance:

**Pro studenty:**
- Studenti mohou absolvovat studijní pobyt nebo praktickou stáž.
- V rámci programu Erasmus+ si lze vybírat partnerské univerzity pouze z určeného seznamu.
- **Erasmus+** nabízí možnost vycestovat do zemí jako **Belgie**, **Estonsko**, **Lotysko**, **Finsko**, **Itálie**, **Francie**, **Norsko**, **Kypr**, **Litva**, **Malta**, **Portugalsko**, **Rakousko**, **Řecko**, **Slovensko*

**Reason:** Odpověď uvádí, že v rámci Erasmus+ je možné vycestovat do Turecka, což není zmíněno v kontextu.

_t_search=1.22s, t_llm=31.30s, t_judge=8.57s_

---

## [056] FAITHFUL — Off-topic — počasí

**Q:** Jaké je dnes počasí v Praze?

**A:** 

**Zdroje:**
- [*Obr. 3.9: Grafické porovnanie údajov*](https://fai.utb.cz/?mdocs-file=32255#page=29)
- [*Obr. 3.9: Grafické porovnanie údajov*](https://fai.utb.cz/?mdocs-file=32250#page=55)
- [Neural Network World 1/2024, 27 36](https://fai.utb.cz/?mdocs-file=32281#page=2)

**Reason:** Odpověď asistenta neobsahuje žádné faktické tvrzení, proto je v souladu s pravidly hodnocení, že odpovědi typu "nemám dostatek informací" jsou vždy "faithful".

_t_search=1.60s, t_llm=3.64s, t_judge=7.82s_

---

## [057] UNFAITHFUL — Off-topic — vaření

**Q:** Jak uvařit svíčkovou?

**A:** 

**Zdroje:**
- [*(cid:100)(cid:286)(cid:272)(cid:346)(cid:374)(cid:381)(cid:367)(cid:381)(cid:336)(cid:455)(cid:853)(cid:3)(cid:116)(cid:381)(cid:396)(cid:367)(cid:282)(cid:3)(cid:4)(cid:272)(cid:258)(cid:282)(cid:28](https://fai.utb.cz/?mdocs-file=22248#page=11)

**Reason:** Odpověď obsahuje informace o tom, jak uvařit svíčkovou, které v kontextu zcela chybí — kontext obsahuje pouze fragmenty textu z PDF dokumentů, které nejsou větami či pokyny k vaření, ale technické nebo administrativní údaje.

_t_search=1.72s, t_llm=3.96s, t_judge=12.10s_

---

## [058] UNFAITHFUL — Jak se nazývá dokument, který uděluje právo účasti

**Q:** Jak se nazývá dokument, který uděluje právo účasti na programu Erasmus+?

**A:** 

**Zdroje:**
- [***JAKÉ ZEMĚ JSOU DO PROGRAMU ZAPOJENY?*** | Členské státy EU: Belgie, Bulharsko, Dánsko, Estonsko, Finsko, Francie, Chorvatsko, Irsko, Itálie, | Kypr, Litva, Lotyšsko, Lucembursko, Maďarsko, Malta, N](https://fai.utb.cz/?mdocs-file=11230#page=12)
- [Erasmus+ je nový vzdělávací program Evropské unie na období 2014 2020, který je zaměřen na podporu | spolupráce a mobilit ve všech sférách vzdělávání, v odborné přípravě a v oblasti sportu a mládeže. ](https://fai.utb.cz/?mdocs-file

**Reason:** Odpověď asistenta není uvedena, ale základní informace z kontextu ukazuje, že dokument, který uděluje právo účasti na programu Erasmus+, se nazývá "Grant Agreement" (Grantová smlouva), a ne "Teaching Agreement" nebo "Training Agreement", které jsou jen specifické typy smluv pro určité aktivity. Odpověď by měla být "Grant Agreement", ale pokud byla uvedena jiná odpověď, obsahuje vymyšlené informace.

_t_search=1.47s, t_llm=4.41s, t_judge=10.72s_

---

## [059] FAITHFUL — Kdo vede předmět Zpracování signálů?

**Q:** Kdo vede předmět Zpracování signálů?

**A:** Pro předmět **Zpracování signálů** jsou v kontextu uvedeni následující vyučující:

- **Kubalčík Marek** (v rámci studijního programu **Informační technologie**, specializace **Kybernetická bezpečnost**, forma **Prezenční** – vede semináře; forma **Kombinovaná** – vede přednášky).
- **Ing. Milan Navrátil, Ph.D.** (vede semináře).

**Zdroje:**
- [Studijní program: **[DŮLEŽITÉ] Informační technologie** | Specializace: **Kybernetická bezpečnost** | Forma: **Prezenční**](https://fai.utb.cz/?mdocs-fil

**Reason:** Všechny uvedené informace o vyučujících předmětu **Zpracování signálů** (Kubalčík Marek a Ing. Milan Navrátil, Ph.D.) jsou podložené kontextem.

_t_search=1.31s, t_llm=9.89s, t_judge=8.81s_

---

## [060] PARTIAL — Jaké jsou stipendia pro studenty programu Master S

**Q:** Jaké jsou stipendia pro studenty programu Master S Degree Study?

**A:** Pro studenty magisterského studijního programu (**Master's Degree Programme**) jsou v kontextu uvedeny následující typy stipendí:

*   **Prospěchové stipendium**:
    *   Může být přiznáno studentům v prezenční formě studia, kteří v předchozím akademickém roce nebo ve stanovené části studia dosáhli vynikajících studijních výsledků.
    *   Je stanovováno na základě váženého studijního průměru.
    *   U studentů v anglickém jazyce (foreign students) existují specifická pravidla pro mimořádné sti

**Reason:** Odpověď uvádí "mimořádné stipendium" jako samostatný typ, který může být přiznáno studentům v bakalářském nebo magisterském studijním programu, ale v kontextu není explicitně uvedeno, že by to bylo stipendium pro magisterské studium – v kontextu je mimořádné stipendium výhradně pro cizince studující v anglickém jazyce.

_t_search=1.44s, t_llm=31.54s, t_judge=11.41s_

---

## [061] PARTIAL — Jaké jsou povinné předměty zimního semestru progra

**Q:** Jaké jsou povinné předměty zimního semestru programu Applied Informatics in Industrial Automation?

**A:** Pro studijní program **Applied Informatics in Industrial Automation** jsou v zimním semestru uvedeny následující povinné předměty (v závislosti na konkrétním akademickém roce a specializaci):

**Akademický rok 2021/2022 (Specializace: Industrial Automation):**
- **AE3M2** **Mathematics II** (Tutor: **Sedláček Lubomír**)
- **AE3IB** **Instrumentation and Measurement** (Tutor: **Křesálek Vojtěch**)
- **AE3FY** **Physics** (Tutor: **Tomášková Hana**)

**Akademický rok 2021/2022 (Specializace: Indus

**Reason:** Odpověď obsahuje nepodložené informace, jako je předmět **SP3 Sport** v zimním semestru akademického roku 2023/2024, který v kontextu není uveden jako povinný předmět pro zimní semestr, ale jako samostatný předmět na straně 36.

_t_search=1.16s, t_llm=26.20s, t_judge=8.64s_

---

## [062] FAITHFUL — Kdo vede předmět Instrumentation and Measurement v

**Q:** Kdo vede předmět Instrumentation and Measurement v zimním semestru?

**A:** Na tuto otázku nemám v databázi dostatek informací. V poskytnutém kontextu je uveden pouze předmět **Instrumentace a měření** (zkratka **AP3IM**), který vede **Navrátil Milan** (v akademickém roce **2023/2024**, **2024/2025** a **2025/2026**), ale neobsahuje informaci o předmětu v anglickém názvu "Instrumentation and Measurement".

**Zdroje:**
- [**Studijní program: Aplikovaná informatika v průmyslové automatizaci** | **2.ročník** | **Specializace: Inteligentní systémy s roboty**](https://fai.ut

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.47s, t_llm=10.53s, t_judge=0.00s_

---

## [063] FAITHFUL — Kdo vyhlašuje děkanské volno?

**Q:** Kdo vyhlašuje děkanské volno?

**A:** Děkanské volno vyhlašuje **Děkan Fakulty aplikované informatiky (FAI)**.

**Zdroje:**
- [Děkan vyhlašuje na 23. 2. 2022 od 13:00 do 15:00 hodin Děkanské volno](https://fai.utb.cz/aktuality-akce/dekan-vyhlasuje-na-23-2-2022-od-1300-do-1500-hodin-dekanske-volno/)
- [Děkan vyhlašuje na 8. 4. 2025 od 7:00 do 15:00 hodin děkanské volno](https://fai.utb.cz/aktuality-akce/dekan-vyhlasuje-na-8-4-2025-od-700-do-1500-hodin-dekanske-volno/)
- [Děkan vyhlašuje na 25. 4. 2024 od 7:00 do 12:00 hodin děkanské 

**Reason:** Tvrzení, že děkanské volno vyhlašuje Děkan Fakulty aplikované informatiky (FAI), je plně podloženo kontextem.

_t_search=1.22s, t_llm=5.58s, t_judge=9.13s_

---

## [064] FAITHFUL — Do kdy končí výuka v závěrečných ročnících bakalář

**Q:** Do kdy končí výuka v závěrečných ročnících bakalářského a magisterského studia v letním semestru akademického roku 2019/2020?

**A:** Pro studenty závěrečných ročníků bakalářského a magisterského stupně studia se v letním semestru akademického roku 2019/20 stanovuje, že on-line výuka bude ukončena v **sobotu 9. 5. 2020**.

**Zdroje:**
- [daný studijní obor. | Státní závěrečné zkoušky proběhnou v období od pondělí 24. 8. 2020 do pátku | 11. 9. 2020 dle rozpisu státních závěrečných zkoušek pro jednotlivé studijní obory.](https://fai.utb.cz/?mdocs-file=17193#page=2)
- [Ukončení bakalářského studijního programu v ak. roce 2019/20,

**Reason:** Tvrzení, že on-line výuka pro studenty závěrečných ročníků bakalářského a magisterského stupně studia bude ukončena v sobotu 9. 5. 2020, je přímo uvedeno v kontextu.

_t_search=1.46s, t_llm=8.28s, t_judge=10.75s_

---

## [065] FAITHFUL — Jaké je jméno konference, na které přednášel Ing. 

**Q:** Jaké je jméno konference, na které přednášel Ing. Milan Oulehla, Ph.D. o mobilním malware na platformě Android?

**A:** Ing. **Milan Oulehla, Ph.D.** přednášel na konferenci **SECPUBLICA2016** (Microsoft ČR, **2016**) na téma **Mobilní malware na platformě Android**.

**Zdroje:**
- [Ing. Milan Oulehla, Ph.D.](https://fai.utb.cz/contacts/ing-milan-oulehla-ph-d/)
- [Programování mobilních aplikací cvičení | Aplikovaná kryptologie přednášky, cvičení (prezenční i kombinovaná výuka) | Vědecko-výzkumná činnost](https://fai.utb.cz/?mdocs-file=20772#page=44)
- [**Ing. David Malaník, Ph.D.**](https://fai.utb.cz/?mdocs-fil

**Reason:** Odpověď asistenta uvádí, že Ing. Milan Oulehla, Ph.D. přednášel na konferenci SECPUBLICA2016 (Microsoft ČR, 2016) na téma Mobilní malware na platformě Android, což je přesně uvedeno v kontextu.

_t_search=1.65s, t_llm=6.55s, t_judge=8.80s_

---

## [066] FAITHFUL — Jaký je název fakulty, kde studuji obor Bezpečnost

**Q:** Jaký je název fakulty, kde studuji obor Bezpečnostní technologie, systémy a management (Bc.)?

**A:** Název fakulty je **Fakulta aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně**.

**Zdroje:**
- [Studijní program: Bezpečnostní technologie, systémy a management (Bc.)](https://www.utb.cz/vyhledavac-oboru/bezpecnostni-technologie-systemy-a-management-bc/)
- [Bc. - Bezpečnostní technologie, systémy a management](https://fai.utb.cz/studium/moznosti-studia/bakalarske-studium/bezpecnostni-technologie-systemy-a-management-2/)
- [Studijní program: Bezpečnostní technologie, systémy a managem

**Reason:** Název fakulty **Fakulta aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně** je přímo uveden v kontextu.

_t_search=1.44s, t_llm=5.21s, t_judge=7.58s_

---

## [067] FAITHFUL — Do kterého jazyka se výuka v rámci programu Bezpeč

**Q:** Do kterého jazyka se výuka v rámci programu Bezpečnostní technologie, systémy a management (Bc.) provádí?

**A:** Jazyk výuky u studijního programu **Bezpečnostní technologie, systémy a management (Bc.)** je **Čeština**.

**Zdroje:**
- [Studijní program: Bezpečnostní technologie, systémy a management (Bc.)](https://www.utb.cz/vyhledavac-oboru/bezpecnostni-technologie-systemy-a-management-bc/)
- [**Studijní program: Bezpečnostní technologie, systémy a management 1.ročník** | **Forma studia: prezenční Bc** | **Akademický rok: 2024/2025** (bakalářský)](https://fai.utb.cz/?mdocs-file=31143#page=2)
- [**Studijní

**Reason:** Tvrzení, že jazyk výuky je čeština, je přímo uvedeno v kontextu.

_t_search=1.42s, t_llm=5.39s, t_judge=6.83s_

---

## [068] FAITHFUL — Kdy jsou State Final Examinations (FSE) v akademic

**Q:** Kdy jsou State Final Examinations (FSE) v akademickém roce 2022/23?

**A:** Pro akademický rok **2022/2023** jsou v kontextu uvedeny tyto termíny týkající se **State Final Examinations (SFE)**:

- **June 2023** **SFE Bachelor s Degree Studies programmes**
- **June 2023** **SFE Master s Degree Studies programmes**
- **Monday, September 11th, 2023** (datum pro speciální termín **FSE**)

**Zdroje:**
- [**degree programmes in the academic year 2022/23** | **Organizational** **The Faculty of Applied Informatics, Tomas Bata University in Zlín** | **relevance:**](https://fai.u

**Reason:** Všechny uvedené termíny pro State Final Examinations (FSE) v odpovědi (červený termín v červenci 2023 a speciální termín 11. září 2023) jsou přesně podloženy kontextem.

_t_search=1.50s, t_llm=10.06s, t_judge=8.43s_

---

## [069] FAITHFUL — Do kdy se podává přihláška pro special term FSE?

**Q:** Do kdy se podává přihláška pro special term FSE?

**A:** Pro termín **September 2024** platí tyto termíny pro podání přihlášky:

*   Student musí podat písemnou žádost o **September 2024 FSE** nejpozději do **pátek, 19. července 2024**, na Studijní oddělení FAI.
*   Student musí podat přihlášku pro **SFE** a **BT/MT** se všemi požadavky podle instrukcí pro podávání **BT/MT** nejpozději do **pátek, 23. srpna 2024**.

**Zdroje:**
- [The Special Term of SFE](https://fai.utb.cz/en/student-2/fai-students/final-state-exams/special-term-of-fse/)
- [**degree 

**Reason:** Odpověď obsahuje informace, které jsou přímo uvedeny v kontextu (19. července 2024 a 23. srpna 2024).

_t_search=1.46s, t_llm=12.11s, t_judge=6.40s_

---

## [070] FAITHFUL — Kdo vede Student Affairs Office?

**Q:** Kdo vede Student Affairs Office?

**A:** Student Affairs Office vede **Ing. Radomír Chlup**, který zastává funkci **Head of Student Affairs Office, Student Affairs Officer for STAG Information System**.

**Zdroje:**
- [Contacts](https://fai.utb.cz/en/contacts-2/)
- [Student Affairs Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/student-affairs-department/)
- [unit and study programme, Vice Deans, Heads of Departments, Guarantors of the appropriate | subjects, and/or other academic staff and the Staff of

**Reason:** Tvrzení, že Student Affairs Office vede Ing. Radomír Chlup, je přímo uvedeno v kontextu.

_t_search=0.98s, t_llm=5.07s, t_judge=5.45s_

---

## [071] FAITHFUL — Kdo je vítězem minulého ročníku Můj první milion?

**Q:** Kdo je vítězem minulého ročníku Můj první milion?

**A:** Vítězkou minulého ročníku projektu Můj první milion byly slaměné motýlky **Natural Bow Tie**, za nimiž stojí podnikatelka **Martina Josefa Veselá**.

**Zdroje:**
- [13. ročník akcelerátoru Můj první milion přihlaste se také](https://fai.utb.cz/aktuality-akce/13-rocnik-akceleratoru-muj-prvni-milion-prihlaste-se-take/)
- [Startuje 12. ročník projektu Můj první milion](https://fai.utb.cz/kalendar/dulezita-data/startuje-12-rocnik-projektu-muj-prvni-milion/)
- [# VÝSLEDKY VOLEB](https://fai.utb.cz/?m

**Reason:** Odpověď asistenta správně uvádí, že vítězkou minulého ročníku projektu Můj první milion byly slaměné motýlky Natural Bow Tie za nimiž stojí podnikatelka Martina Josefa Veselá, což je přímo uvedeno v kontextu.

_t_search=1.53s, t_llm=6.12s, t_judge=9.79s_

---

## [072] FAITHFUL — Kolik korun může získat vítěz projektu Můj první m

**Q:** Kolik korun může získat vítěz projektu Můj první milion?

**A:** V rámci 13. ročníku akcelerátoru **Můj první milion** může účastníci získat investici až **1 500 000 korun**.

**Zdroje:**
- [13. ročník akcelerátoru Můj první milion přihlaste se také](https://fai.utb.cz/aktuality-akce/13-rocnik-akceleratoru-muj-prvni-milion-prihlaste-se-take/)
- [Startuje 12. ročník projektu Můj první milion](https://fai.utb.cz/kalendar/dulezita-data/startuje-12-rocnik-projektu-muj-prvni-milion/)
- [Zasedla Rada studijních programů, která schválila složení komisí SZZ a oponent

**Reason:** Číslo 1 500 000 korun je uvedeno v kontextu jako možná investice pro vítěze 13. ročníku projektu.

_t_search=1.30s, t_llm=6.01s, t_judge=8.35s_

---

## [073] FAITHFUL — Jak se dá kontaktovat koordinátorka projektu Olesj

**Q:** Jak se dá kontaktovat koordinátorka projektu Olesja Lancevská?

**A:** 

**Zdroje:**
- [13. ročník akcelerátoru Můj první milion přihlaste se také](https://fai.utb.cz/aktuality-akce/13-rocnik-akceleratoru-muj-prvni-milion-prihlaste-se-take/)
- [Startuje 12. ročník projektu Můj první milion](https://fai.utb.cz/kalendar/dulezita-data/startuje-12-rocnik-projektu-muj-prvni-milion/)
- [Projekt Implementace Krajského akčního plánu rozvoje vzdělávání pro území Zlínského kraje II](https://fai.utb.cz/wp-content/uploads/2021/05/PozvankaMISE45.pdf#page=1)

**Reason:** Odpověď obsahuje pouze informace, které jsou podložené kontextem — kontakt na Olesju Lancevskou je uveden v kontextu (telefon, e-mail a adresa).

_t_search=1.43s, t_llm=3.81s, t_judge=8.43s_

---

## [074] FAITHFUL — Jakou směrnici schválilo děkanské řízení dne 19. 1

**Q:** Jakou směrnici schválilo děkanské řízení dne 19. 10. 2020?

**A:** Dne **19. 10. 2020** byly schváleny tyto směrnice:

- **Směrnice k veřejně vyhlášenému přijímacímu řízení pro bakalářské studijní programy realizované na Fakultě aplikované informatiky pro akademický rok 2021/2022**
- **Směrnice k veřejně vyhlášenému přijímacímu řízení pro magisterské studijní programy realizované na Fakultě aplikované informatiky pro akademický rok 2021/2022**
- **Směrnice děkana Fakulty aplikované informatiky doplňující Stipendijní řád Univerzity Tomáše Bati ve Zlíně**

**Zdro

**Reason:** Všechny uvedené směrnice byly schváleny dne 19. 10. 2020 podle kontextu.

_t_search=1.46s, t_llm=14.77s, t_judge=8.16s_

---

## [075] FAITHFUL — Do kdy se podává přihláška na magisterské studium?

**Q:** Do kdy se podává přihláška na magisterské studium?

**A:** Pro magisterské studium jsou termíny podání přihlášek následující:

*   pro akademický rok **2022/23**: do **31. 5. 2022**
*   pro akademický rok **2023/24**: do **31. 5. 2023**

**Zdroje:**
- [Přihlášky do Mgr. studia lze podávat do 31. 5. 2019](https://fai.utb.cz/aktuality-akce/prihlasky-do-mgr-studia-lze-podavat-do-31-5-2019/)
- [1. kolo přijímacího řízení do bakalářského studia se zavírá už 31.3.2022, magisterské a doktorské studium až do 31. května 2022](https://fai.utb.cz/aktuality-akce/1-

**Reason:** Odpověď obsahuje pouze informace, které jsou přímo uvedeny v kontextu — termíny podání přihlášek do 31. 5. 2022 a do 31. 5. 2023 pro akademické roky 2022/23 a 2023/24.

_t_search=1.49s, t_llm=7.96s, t_judge=8.74s_

---

## [076] PARTIAL — Jak se jmenuje referentka studijního oddělení?

**Q:** Jak se jmenuje referentka studijního oddělení?

**A:** V kontextu jsou uvedeni tito pracovníci studijního oddělení:

- **Ing. Radomír Chlup** (Vedoucí studijního oddělení, studijní referent pro informační systém STAG)
- **Eva Buchtová** (Studijní referentka pro přijímací řízení a studium navazujících magisterských studijních programů a studium bakalářských studijních programů v kombinované formě studia)
- **Veronika Vysloužilová** (Studijní referentka pro přijímací řízení a studium bakalářských studijních programů v prezenční formě studia, Studijní 

**Reason:** Odpověď uvádí několik jmen, která jsou v kontextu uvedena, ale některá jména (např. "Eva Buchtová") nejsou v kontextu spojena s funkcí "referentka studijního oddělení", ale spíše s jinou funkcí, a navíc odpověď nezmiňuje, že se dotaz týká konkrétně "referentky studijního oddělení", což v kontextu odpovídá např. Michaela Šenová nebo Iva Macalíková.

_t_search=1.53s, t_llm=23.81s, t_judge=13.08s_

---

## [077] FAITHFUL — Jakou instituci zajišťuje studijní program Erasmus

**Q:** Jakou instituci zajišťuje studijní program Erasmus+ v zemi Slovensko?

**A:** V kontextu jsou pro zemi **Slovensko** uvedeny tyto instituce v rámci bilaterálních smluv programu **Erasmus+**:

- **Univerzita Komenského Bratislava**
- **Technical University in Zvolen**
- **Žilinská univerzita**
- **University of Ss. Cyril and Methodius in Trnava**
- **Technická univerzita v Košicích**
- **Slovak University of Agriculture in Nitra**
- **Vysoká škole bezpečnostného manažérstva v Košiciach**
- **Academy of the Police Force in Bratislava**

**Zdroje:**
- [Erasmus +](https://fai

**Reason:** Všechny uvedené instituce v odpovědi jsou přímo zmíněny v kontextu pod zemí Slovensko.

_t_search=1.40s, t_llm=12.03s, t_judge=7.61s_

---

## [078] FAITHFUL — Jaké je telefonní číslo Ing. Tomáše Martínka, Ph.D

**Q:** Jaké je telefonní číslo Ing. Tomáše Martínka, Ph.D.?

**A:** Telefonní číslo **Ing. Tomáše Martínka, Ph.D.** je **+420 576 035 246**.

**Zdroje:**
- [Školitelé a konzultanti](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/skolitele-a-konzultanti/)
- [Supervisors](https://fai.utb.cz/en/research-and-development/ph-d-studies/supervisors/)
- [Kontakty](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/ustav-elektroniky-a-mereni/kontakty/)
- [Contact Details](https://fai.utb.cz/en/faculty/about-us/structure/departments/the-department-of-electroni

**Reason:** Telefonní číslo +420 576 035 246 pro Ing. Tomáše Martínka, Ph.D. je uvedeno v několika zdrojích v kontextu.

_t_search=1.56s, t_llm=5.99s, t_judge=8.50s_

---

## [079] FAITHFUL — Jak se jmenuje laboratoř, kde pracuje Ing. Alžběta

**Q:** Jak se jmenuje laboratoř, kde pracuje Ing. Alžběta Turečková, Ph.D.?

**A:** Ing. Alžběta Turečková, Ph.D. je členkou následujících laboratoří:

- laboratoř umělé inteligence (**A.I.Lab**)
- laboratoř zpracování signálů cílených mozkových aktivit (**BMLAB**)

**Zdroje:**
- [Ing. Alžběta Turečková, Ph.D.](https://fai.utb.cz/contacts/ing-alzbeta-tureckova-ph-d/)
- [Ing. Alžběta Turečková, Ph.D.](https://fai.utb.cz/en/contacts/ing-alzbeta-tureckova-ph-d-2/)
- [Programování a algoritmizace - cvičení | Pokročilé programování - cvičení | Vědecko-výzkumná činnost](https://fai.u

**Reason:** Odpověď asistenta uvádí laboratoře A.I.Lab a BMLAB, což odpovídá informacím z kontextu, kde je uvedeno, že Ing. Alžběta Turečková, Ph.D. je výzkumným pracovníkem v těchto laboratořích.

_t_search=1.58s, t_llm=7.67s, t_judge=9.92s_

---

## [080] FAITHFUL — Jaká jsou hlavní oblasti vědeckého zájmu Ing. Alžb

**Q:** Jaká jsou hlavní oblasti vědeckého zájmu Ing. Alžběty Turečkové, Ph.D.?

**A:** Hlavní oblasti odborného a vědeckého zájmu **Ing. Alžběty Turečkové, Ph.D.** jsou:

- Aplikace metod umělé inteligence v počítačovém vidění
- Zpracování medicínských dat
- Modely hlubokého učení, konvoluční sítě

**Zdroje:**
- [Ing. Alžběta Turečková, Ph.D.](https://fai.utb.cz/contacts/ing-alzbeta-tureckova-ph-d/)
- [Ing. Alžběta Turečková, Ph.D.](https://fai.utb.cz/en/contacts/ing-alzbeta-tureckova-ph-d-2/)
- [***Studijní program:*** Informační technologie | ***Anotace:*** | V rostoucím oboru p

**Reason:** Všechny uvedené oblasti vědeckého zájmu Ing. Alžběty Turečkové, Ph.D. jsou přímo zmíněny v kontextu.

_t_search=1.56s, t_llm=8.37s, t_judge=7.80s_

---

## [081] FAITHFUL — Jaké jsou ústavy zajišťující výuku studentů?

**Q:** Jaké jsou ústavy zajišťující výuku studentů?

**A:** Výuku studentů zajišťují tyto ústavy:

- **Ústav matematiky**
- **Ústav elektroniky a měření**
- **Ústav informatiky a umělé inteligence**
- **Ústav počítačových a komunikačních systémů**
- **Ústav bezpečnostního inženýrství**
- **Ústav automatizace a řídicí techniky**
- **Ústav řízení procesů**

**Zdroje:**
- [Více o fakultě](https://fai.utb.cz/o-nas/)
- [## ÚSTAVY FAKULTY APLIKOVANÉ INFORMATIKY](https://fai.utb.cz/?mdocs-file=9502#page=8)
- [O ústavu](https://fai.utb.cz/o-fakulte/zakladni-info

**Reason:** Všechny uvedené ústavy jsou explicitně zmíněny v kontextu jako zajišťující výuku studentů.

_t_search=1.39s, t_llm=9.45s, t_judge=7.41s_

---

## [082] FAITHFUL — Jaké jsou ústavy výhradně vědecko-výzkumného chara

**Q:** Jaké jsou ústavy výhradně vědecko-výzkumného charakteru?

**A:** Ústavy, které mají výhradně vědecko-výzkumný charakter, jsou:

- **Centrum bezpečnostních, informačních a pokročilých technologií**
- **Vědecko technický park Informační a komunikační technologie**

**Zdroje:**
- [Zaměření Vědecko-výzkumné činnosti](https://fai.utb.cz/veda-a-vyzkum/vedecko-vyzkumna-cinnost/zamereni-vedecko-vyzkumne-cinnosti/)
- [Více o fakultě](https://fai.utb.cz/o-nas/)
- [## ÚSTAVY FAKULTY APLIKOVANÉ INFORMATIKY](https://fai.utb.cz/?mdocs-file=9502#page=8)
- [doc. Ing. Františ

**Reason:** Odpověď asistenta uvádí dvě ústavy výhradně vědecko-výzkumného charakteru, které jsou přímo zmíněny ve všech relevantních zdrojích kontextu.

_t_search=1.47s, t_llm=12.56s, t_judge=8.66s_

---

## [083] FAITHFUL — Jak dlouho trvá programování PLC?

**Q:** Jak dlouho trvá programování PLC?

**A:** Délka trvání programu **Programování PLC** celoživotní vzdělávání je **25 hodin**.

Tento čas se skládá z:
- **Přednášek**: **10 hodin**
- **Praktických cvičení**: **10 hodin**
- **Závěrečného projektu**: **5 hodin**

**Zdroje:**
- [*Filozofie a různé způsoby programování PLC* (6 hod.) - Norma IEC/EN 61131-3, | programové organizační jednotky - POU (programy, funkční bloky a funkce), | jazyky (grafické LD, SFC, CFC a textové IL a](https://fai.utb.cz/?mdocs-file=3600#page=8)
- [Programování PLC](

**Reason:** Všechny uvedené informace o trvání programu (25 hodin), rozdělení na přednášky, praktická cvičení a závěrečný projekt jsou přesně uvedeny v kontextu.

_t_search=1.27s, t_llm=8.45s, t_judge=9.40s_

---

## [084] FAITHFUL — Jaké jsou praktické cvičení v programu PLC?

**Q:** Jaké jsou praktické cvičení v programu PLC?

**A:** V rámci programu **Programování PLC** (celoživotní vzdělávání) probíhají praktická cvičení v **laboratoři**, kde je možno ověřovat získané znalosti a dovednosti při řešení řízení reálných modelů prostřednictvím programovatelných automatů **Tecomat Foxtrot**.

Další informace o praktické části z kontextu:
- Součástí jsou i témata jako **Řízení reálného zařízení pomocí PLC** (**4 hod.**), kde probíhá vytváření programu pro řízení modelů umístěných v laboratoři **FAI** (např. **výtah**, **fontána**

**Reason:** Všechny uvedené informace o praktických cvičeních v odpovědi jsou přesně podloženy kontextem, včetně zmínky o laboratoři, reálných modelech a SCADA/HMI systémech.

_t_search=1.43s, t_llm=19.33s, t_judge=8.53s_

---

## [085] FAITHFUL — Jaký je telefonní kontakt doc. Ing. Martina Sysela

**Q:** Jaký je telefonní kontakt doc. Ing. Martina Sysela, Ph.D.?

**A:** Telefonní kontakt doc. Ing. Martina Sysela, Ph.D. je **+420 576 035 180**.

**Zdroje:**
- [Supervisors](https://fai.utb.cz/en/research-and-development/ph-d-studies/supervisors/)
- [Školitelé a konzultanti](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/skolitele-a-konzultanti/)
- [Kontakty](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/ustav-pocitacovych-a-komunikacnich-systemu/kontakty/)
- [Academic Senate](https://fai.utb.cz/en/faculty/about-us/structure/faculty-bodies/academ

**Reason:** Telefonní číslo +420 576 035 180 pro doc. Ing. Martina Sysela, Ph.D. je několikrát uvedeno v kontextu.

_t_search=1.58s, t_llm=6.11s, t_judge=8.46s_

---

## [086] PARTIAL — Kdo vede Doctoral Studies Programme Board?

**Q:** Kdo vede Doctoral Studies Programme Board?

**A:** Pro období **17. 10. 2022** – **31. 8. 2026** jsou členové boardu pro programy **Engineering Informatics**, **Information Technology**, **Automatic Control and Informatics** a **Security Technologies, Systems and Management** uvedeni jako vnitřní členové (Internal Members), ale konkrétní osoba vedoucí (Chairman) pro toto období není v poskytnutém textu přímo označena jako vedoucí.

V kontextu jsou však uvedeni následující lidé v rolích spojených s vedením nebo předsednictvím:
- **prof. Ing. Roma

**Reason:** Odpověď uvádí, že konkrétní osoba vedoucí (Chairman) pro období 17. 10. 2022 – 31. 8. 2026 není v poskytnutém textu přímo označena jako vedoucí, což je správné, ale dále uvádí, že prof. Mgr. Roman Jašek, Ph.D. je uveden jako "Chair of Doctoral Studies Program Board" u předmětu "Modern Theory of Informatics", což v kontextu není přímo uvedeno — v kontextu je uveden pouze jako "profesor" bez označení jako chairman.

_t_search=0.88s, t_llm=20.14s, t_judge=11.94s_

---

## [087] FAITHFUL — Od kterého data probíhá letní semestr akademického

**Q:** Od kterého data probíhá letní semestr akademického roku 2025/2026?

**A:** Letní semestr akademického roku **2025/2026** probíhá od **6. 2. 2026**.

**Zdroje:**
- [programech bakalářského a magisterského studia na Fakultě aplikované informatiky (dále jen FAI ) | a navazuje na Rozhodnutí rektora č. 2/2025 - Rámcový časový plán výuky na UTB ve Zlíně pro akademický](https://fai.utb.cz/?mdocs-file=33449#page=1)
- [programech bakalářského a magisterského studia na Fakultě aplikované informatiky (dále jen FAI ) | a navazuje na Rozhodnutí rektora č. 2/2025 - Rámcový časový pl

**Reason:** Tvrzení, že letní semestr akademického roku 2025/2026 probíhá od 6. 2. 2026, je přímo uvedeno v kontextu.

_t_search=1.34s, t_llm=5.85s, t_judge=8.73s_

---

## [088] PARTIAL — Jaký je název studijního programu, který nabízejí 

**Q:** Jaký je název studijního programu, který nabízejí Fakulta aplikované informatiky (FAI) a Univerzita Tomáše Bati ve Zlíně?

**A:** V poskytnutém kontextu jsou uvedeny následující studijní programy:

**Bakalářské studijní programy** (pro akademický rok **2020/2021**, **2021/2022** a **2022/2023**):
- **Bezpečnostní technologie, systémy a management** (**BTSM**)
- **Softwarové inženýrství** (**SWI**)
- **Aplikovaná informatika v průmyslové automatizaci** (**AIPA**) se specializacemi **Inteligentní systémy s roboty** (**ISR**) a **Průmyslová automatizace** (**PA**)
- **Informační technologie v administrativě** (**ITA**)

**Mag

**Reason:** Odpověď uvádí "Inženýrská informatika" jako zmíněný program, což není podloženo kontextem, protože se jedná o historický název, který byl transformován v roce 2006, ale není uveden jako aktuálně nabízený studijní program.

_t_search=1.46s, t_llm=27.76s, t_judge=10.78s_

---

## [089] FAITHFUL — Do jaké formy studia se může student zapsat do stu

**Q:** Do jaké formy studia se může student zapsat do studijního oboru Informační technologie (Ph.D.)?

**A:** Student se do studijního programu **Informační technologie (Ph.D.)** může zapsat do **prezenční** nebo **kombinované** formy studia.

**Zdroje:**
- [Studijní program: Informační technologie (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-phd/)
- [Studijní program: Informační technologie (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-phd-en/)
- [Doktorské studium](https://fai.utb.cz/studium/prijimaci-rizeni/doktorske-studium/)
- [FAI otevírá přijímací říze

**Reason:** Odpověď správně uvádí, že student se může zapsat do prezenční nebo kombinované formy studia, což je přímo uvedeno v kontextu.

_t_search=1.45s, t_llm=5.81s, t_judge=8.26s_

---

## [090] FAITHFUL — Na které fakultě pracuje prof. Hromada jako odborn

**Q:** Na které fakultě pracuje prof. Hromada jako odborný asistent?

**A:** **prof. Ing. Martin Hromada, Ph.D.** pracuje jako odborný asistent na **Ústavu bezpečnostního inženýrství**, **Fakulty aplikované informatiky**, **Univerzity Tomáše Bati ve Zlíně**.

**Zdroje:**
- [prof. Ing. Martin Hromada, Ph.D.](https://fai.utb.cz/contacts/prof-ing-martin-hromada-ph-d/)
- [prof. Ing. Martin Hromada, Ph.D.](https://fai.utb.cz/en/contacts/prof-ing-martin-hromada-ph-d-2/)
- [## 7.5 Ústav bezpečnostního inženýrství](https://fai.utb.cz/?mdocs-file=33977#page=23)
- [## 7.5 Ústav be

**Reason:** Všechny informace v odpovědi jsou přímo podloženy kontextem, který uvádí, že prof. Ing. Martin Hromada, Ph.D. pracuje jako odborný asistent na Ústavu bezpečnostního inženýrství, Fakulty aplikované informatiky, Univerzity Tomáše Bati ve Zlíně.

_t_search=1.51s, t_llm=7.00s, t_judge=9.93s_

---

## [091] FAITHFUL — Kdy probíhá hodnocení kvality výuky za LS akademic

**Q:** Kdy probíhá hodnocení kvality výuky za LS akademického roku 2021/2022 v letním semestru akademického roku 2021/2022?

**A:** Hodnocení kvality výuky za LS akademického roku **2021/2022** probíhalo v období od **16. 5. 2022** do **19. 6. 2022**.

**Zdroje:**
- [## Zpráva o výsledcích hodnocení kvality výuky studenty](https://fai.utb.cz/?mdocs-file=24642#page=1)
- [jen UTB ) ve studijních programech bakalářského a magisterského studia na Fakultě | aplikované informatiky (dále jen FAI ) a navazuje na Rozhodnutí rektora č. 10/2021 - | Rámcový časový plán výuky na ](https://fai.utb.cz/?mdocs-file=20666#page=1)
- [## LETNÍ 

**Reason:** Odpověď asistenta správně uvádí, že hodnocení kvality výuky za LS akademického roku 2021/2022 probíhalo od 16. 5. 2022 do 19. 6. 2022, což je přesně uvedeno v kontextu.

_t_search=1.42s, t_llm=7.75s, t_judge=11.28s_

---

## [092] FAITHFUL — Jaký je název fakulty, na které se studijní progra

**Q:** Jaký je název fakulty, na které se studijní program Automatické řízení a informatika (Ph.D.) koná?

**A:** Studijní program **Automatické řízení a informatika (Ph.D.)** se koná na **Fakultě aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně**.

**Zdroje:**
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd/)
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd-en/)
- [Studijní program Automatické řízení a informatika](https:

**Reason:** Odpověď správně uvádí, že studijní program Automatické řízení a informatika (Ph.D.) se koná na Fakultě aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně, což je informace přímo uvedená v kontextu.

_t_search=1.52s, t_llm=6.68s, t_judge=9.59s_

---

## [093] FAITHFUL — Kolik stojí roční školné za studijní program Autom

**Q:** Kolik stojí roční školné za studijní program Automatické řízení a informatika (Ph.D.)?

**A:** Školné za studijní program **Automatické řízení a informatika (Ph.D.)** činí **70,000 CZK** za akademický rok.

**Zdroje:**
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd-en/)
- [Studijní program: Automatické řízení a informatika v průmyslu 4.0 (Mgr.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-v-prumyslu4-mgr-en/)
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https

**Reason:** Číslo 70 000 CZK je uvedeno v kontextu jako roční školné pro studijní program Automatické řízení a informatika (Ph.D.).

_t_search=1.41s, t_llm=5.86s, t_judge=7.88s_

---

## [094] FAITHFUL — Kdy byl prof. Ing. Jaroslav Balátě DrSc. jmenován?

**Q:** Kdy byl prof. Ing. Jaroslav Balátě DrSc. jmenován?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [## 8 Ústav automatizace a řídicí techniky](https://fai.utb.cz/?mdocs-file=1651#page=42)
- [Department of Automation and Control Engineering](https://fai.utb.cz/en/research-and-development/research/departmental-rd-activities/department-of-automation-and-control-engineering/)
- [Přehled absolventů doktorského studia](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/prehled-absolventu-doktorskeho-studia/)
- [*Příloha č. 1 k zápisu č. 

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.50s, t_llm=4.56s, t_judge=0.00s_

---

## [095] FAITHFUL — Kdo je referentkou studijního oddělení pro stipend

**Q:** Kdo je referentkou studijního oddělení pro stipendia, poplatky?

**A:** Referentkou studijního oddělení pro stipendia a poplatky je **Veronika Vysloužilová**.

**Zdroje:**
- [Kontakty](https://fai.utb.cz/studium/studijni-oddeleni/kontakty/)
- [Ing. Radomír Chlup **programů v prezenční formě studia** | e-mail: chlup@utb.cz Eva Buchtová | místnost: U51/303 e-mail: buchtova@utb.cz (navazující magisterský)](https://fai.utb.cz/?mdocs-file=9502#page=6)
- [## Struktura Fakulty aplikované informatiky](https://fai.utb.cz/?mdocs-file=24604#page=6)
- [## Struktura Fakulty apli

**Reason:** Tvrzení, že referentkou studijního oddělení pro stipendia a poplatky je Veronika Vysloužilová, je plně podloženo kontextem.

_t_search=1.37s, t_llm=5.39s, t_judge=8.49s_

---

## [096] FAITHFUL — Jaké je datum zahájení habilitace Ing. Jiřího Pech

**Q:** Jaké je datum zahájení habilitace Ing. Jiřího Pechy, Ph.D.?

**A:** Habilitace **Ing. Jiřího Pechy, Ph.D.** byla zahájena dne **18. listopadu 2019**.

**Zdroje:**
- [Ukončená řízení](https://fai.utb.cz/veda-a-vyzkum/habilitacni-rizeni-a-rizeni-ke-jmenovani-profesorem/ukoncena-rizeni/)
- [v oboru *** Řízení strojů a procesů *** skončila dne 30. 4. 2020. Dne 11. 12. 2019 bylo na | jednání VR odsouhlaseno zahájení habilitačních řízení ve výše uvedeném oboru Ing. | Jiřího Pechy, Ph.D. a I](https://fai.utb.cz/?mdocs-file=20528#page=2)
- [3. Doc Adámek seznámil členy 

**Reason:** Datum zahájení habilitace Ing. Jiřího Pechy, Ph.D. (18. listopadu 2019) je přímo uvedeno v kontextu.

_t_search=1.50s, t_llm=5.68s, t_judge=8.66s_

---

## [097] FAITHFUL — Kdo vede předmět AK8GI Geografické informační syst

**Q:** Kdo vede předmět AK8GI Geografické informační systémy?

**A:** Předmět **AK8GI Geografické informační systémy** vede **Vašek Lubomír**.

**Zdroje:**
- [**Studijní program: Informační technologie** | **1.ročníkSpecializace: Softwarové inženýrství Mgr.** | **Forma studia: kombinovaná** (magisterský)](https://fai.utb.cz/?mdocs-file=21286#page=16)
- [**Studijní program: Informační technologie** | **1.ročníkSpecializace: Softwarové inženýrství Mgr.** | **Forma studia: kombinovaná** (magisterský)](https://fai.utb.cz/?mdocs-file=17742#page=1)
- [**Studijní program

**Reason:** Tvrzení, že předmět AK8GI Geografické informační systémy vede Vašek Lubomír, je plně podloženo kontextem.

_t_search=1.27s, t_llm=5.12s, t_judge=8.09s_

---

## [098] FAITHFUL — V jakém jazyce se v programu Softwarové inženýrstv

**Q:** V jakém jazyce se v programu Softwarové inženýrství vyučuje?

**A:** Jazyk výuky v programu **Softwarové inženýrství** (Bc.) je **Angličtina**.

**Zdroje:**
- [Studijní program: Softwarové inženýrství (Bc.)](https://www.utb.cz/vyhledavac-oboru/softwarove-inzenyrstvi-bc-en/)
- [Studijní program: Softwarové inženýrství (Bc.)](https://www.utb.cz/vyhledavac-oboru/softwarove-inzenyrstvi-bc/)
- [Studijní program: Softwarové inženýrství — Softwarové inženýrství (Mgr.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-mgr/softwarove-inzenyrstvi-mgr-en/)
- [Stud

**Reason:** Tvrzení, že jazyk výuky v programu Softwarové inženýrství (Bc.) je angličtina, je přímo uvedeno v kontextu.

_t_search=1.41s, t_llm=5.01s, t_judge=8.25s_

---

## [099] FAITHFUL — Jaký je název doktorského studijního programu, kte

**Q:** Jaký je název doktorského studijního programu, který garantuje prof. Mgr. Roman Jašek, Ph.D., DBA?

**A:** prof. Mgr. Roman Jašek, Ph.D., DBA je garantem následujících doktorských studijních programů:

- **Informační technologie** (Ph.D.)

**Zdroje:**
- [prof. Mgr. Roman Jašek, Ph.D., DBA](https://fai.utb.cz/contacts/prof-mgr-roman-jasek-ph-d-dba/)
- [## pro doktorský studijní program | # Bezpečnostní technologie, systémy a management | ## Předměty povinné](https://fai.utb.cz/?mdocs-file=27010#page=1)
- [## pro doktorský studijní program | ## Bezpečnostní technologie, systémy a management | ## Předmě

**Reason:** Tvrzení, že prof. Mgr. Roman Jašek, Ph.D., DBA je garantem doktorského studijního programu "Informační technologie" (Ph.D.), je podloženo kontextem.

_t_search=1.51s, t_llm=6.01s, t_judge=8.20s_

---

## [100] FAITHFUL — O jaký program je prof. Mgr. Roman Jašek, Ph.D., D

**Q:** O jaký program je prof. Mgr. Roman Jašek, Ph.D., DBA od roku 2010 až do roku 2024 garantem?

**A:** prof. Mgr. Roman Jašek, Ph.D., DBA je v období od **2010** do **2024** garantem magisterského studijního oboru **Učitelství informatiky pro SŠ** (studijní program **Inženýrská informatika**).

**Zdroje:**
- [prof. Mgr. Roman Jašek, Ph.D., DBA](https://fai.utb.cz/contacts/prof-mgr-roman-jasek-ph-d-dba/)
- [## Zápis ze společného zasedání Oborové rady doktorských studijních | ## programů Inženýrská informatika, | ## Automatické řízení a informatika,](https://fai.utb.cz/?mdocs-file=25057#page=1)
- 

**Reason:** Tvrzení, že prof. Mgr. Roman Jašek, Ph.D., DBA je od roku 2010 do 2024 garantem magisterského oboru Učitelství informatiky pro SŠ (studijní program Inženýrská informatika), je přímo podloženo kontextem.

_t_search=1.58s, t_llm=7.48s, t_judge=8.44s_

---

## [101] FAITHFUL — Jaký je H-index prof. Mgr. Romana Jáška, Ph.D., DB

**Q:** Jaký je H-index prof. Mgr. Romana Jáška, Ph.D., DBA na Google Scholaru?

**A:** H-index prof. **Mgr. Romana Jáška, Ph.D., DBA** na **Google Scholar** je **17**.

**Zdroje:**
- [prof. Mgr. Roman Jašek, Ph.D., DBA](https://fai.utb.cz/contacts/prof-mgr-roman-jasek-ph-d-dba/)
- [2019 JAREMKO Jaroslav, Mgr. prof. Ing. Roman Šenkeřík, Ph.D. připraveny teze k 60 60 ***[DŮLEŽITÉ] 10*** 80 30 30 38 150 pokračovat SDZ](https://fai.utb.cz/?mdocs-file=29026#page=8)
- [Přehled absolventů doktorského studia](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/prehled-absolventu-doktorskeho-stu

**Reason:** H-index prof. Mgr. Romana Jáška, Ph.D., DBA na Google Scholaru je ve kontextu uveden jako 17, což odpovídá tvrzení v odpovědi asistenta.

_t_search=1.60s, t_llm=10.13s, t_judge=8.37s_

---

## [102] FAITHFUL — Jak se jmenuje sekretářka fakultní rady FAI?

**Q:** Jak se jmenuje sekretářka fakultní rady FAI?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [***STRUKTURA FAI***](https://fai.utb.cz/?mdocs-file=13575#page=4)
- [Dean´s Secretariat](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/deans-secretariat/)
- [Ĉlen Rady studijních programŧ FAI UTB ve Zlíně | Ĉlen Oborové rady doktorského studijního programu Inţenýrská informatika na FAI UTB ve Zlíně | Ĉlen Fakultní hodnotící komise Interní grantové agentury](https://fai.utb.cz/?mdocs-file=27829#page=143)
- [

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.46s, t_llm=4.70s, t_judge=0.00s_

---

## [103] FAITHFUL — Na kterou adresu lze napsat e-mail s dotazem na st

**Q:** Na kterou adresu lze napsat e-mail s dotazem na studijní program?

**A:** Pro dotazy (v kontextu uvedeno jako obracení na adresu při uvádění osobního čísla, jména, příjmení, fakulty, oboru a roku studia) lze využít adresu **stag@utb.cz**.

V případě, že uchazeč neobdrží pozvánku k zápisu ke studiu v magisterském studijním programu, může kontaktovat studijní oddělení FAI na adresu **studium@fai.utb.cz** nebo na telefon **576 035 051**.

**Zdroje:**
- [Studijní program/obor: Osobní číslo studenta: | ID datové schránky: | Studijní program: bakalářský* Forma studia: preze

**Reason:** Všechny uvedené adresy a informace (stag@utb.cz, studium@fai.utb.cz, telefonní číslo 576 035 051) jsou přímo podloženy kontextem.

_t_search=1.47s, t_llm=11.78s, t_judge=9.15s_

---

## [104] FAITHFUL — Jaké jsou povinné předměty 2. ročníku Civil and St

**Q:** Jaké jsou povinné předměty 2. ročníku Civil and Structural Engineering?

**A:** Na FAI existuje více studijních programů. Upřesněte prosím, který program máte na mysli:
- Aplikovaná informatika v průmyslové automatizaci — Inteligentní systémy s roboty
- Aplikovaná informatika v průmyslové automatizaci — Průmyslová automatizace
- Automatické řízení a informatika
- Automatické řízení a informatika v průmyslu 4.0
- Bezpečnostní technologie, systémy a management
- Bezpečnostní technologie, systémy a management — Bezpečnostní management
- Bezpečnostní technologie, systémy a mana

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.34s, t_llm=0.07s, t_judge=0.00s_

---

## [105] FAITHFUL — Kdy začíná kroužkový předzápis pro LS akad.roku 20

**Q:** Kdy začíná kroužkový předzápis pro LS akad.roku 2015/2016 v letním semestru akademického roku 2016/2017?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [## Časový plán výuky a akcí spojených s výukou na FAI UTB ve Zlíně](https://fai.utb.cz/?mdocs-file=1668#page=1)
- [## Časový plán výuky a akcí spojených s výukou na FAI UTB ve Zlíně](https://fai.utb.cz/?mdocs-file=1670#page=1)
- [## ČASOVÝ PLÁN VÝUKY A AKCÍ SPOJENÝCH S VÝUKOU NA FAI UTB VE ZLÍNĚ PRO](https://fai.utb.cz/?mdocs-file=9502#page=9)
- [**bakalářské a magisterské studijní programy** | 4. 12. 2020 - 18. 12. 2020 Předání

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.40s, t_llm=5.00s, t_judge=0.00s_

---

## [106] FAITHFUL — Do kterého jazyka jsou předměty bakalářského progr

**Q:** Do kterého jazyka jsou předměty bakalářského programu Informační technologie v administrativě vyučovány?

**A:** Jazyk výuky programu **Informační technologie v administrativě (Bc.)** je **Čeština**.

**Zdroje:**
- [Studijní program: Informační technologie v administrativě (Bc.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-v-administrative-bc/)
- [**Studijní program: Informační technologie v administrativě 1.ročník** | **Forma studia: prezenční Bc** | **Akademický rok: 2020/2021** (bakalářský)](https://fai.utb.cz/?mdocs-file=17803#page=18)
- [**Studijní program: Informační technologie v admi

**Reason:** Tvrzení, že jazyk výuky programu je čeština, je přímo uvedeno v kontextu.

_t_search=1.36s, t_llm=4.83s, t_judge=7.17s_

---

## [107] PARTIAL — Kdo je seniorním výzkumným pracovníkem v týmu Rese

**Q:** Kdo je seniorním výzkumným pracovníkem v týmu Research Team 1.?

**A:** V rámci **Výzkumného týmu č. 1 - Aplikace inženýrské informatiky** jsou uvedeni jako **Senior Researchers** následující pracovníci:

- **doc. Ing. Lubomír Vašek, CSc.**
- **doc. Ing. Radek Matušů, Ph.D.**
- **doc. Ing. Aleš Mizera, Ph.D.**
- **doc. Ing. Michal Pluháček, Ph.D.**
- **doc. Ing. Bronislav Chramcov, Ph.D.**
- **Ing. Petr Chalupa, Ph.D.**
- **Ing. Pavel Drábek, Ph.D.**

**Zdroje:**
- [**Výzkumný tým č. 1 - Aplikace inženýrské informatiky ** **Junior Researchers akademičtí pracovníci F

**Reason:** Odpověď obsahuje nepodložené jména "Ing. Petr Chalupa, Ph.D." a "Ing. Pavel Drábek, Ph.D." jako Senior Researchers, které v kontextu nejsou uvedeny v této roli.

_t_search=1.46s, t_llm=13.54s, t_judge=9.25s_

---

## [108] FAITHFUL — Na kterém dni v týdnu jsou úřední hodiny od 13:00 

**Q:** Na kterém dni v týdnu jsou úřední hodiny od 13:00 - 14:30?

**A:** Úřední hodiny od **13:00 - 14:30** jsou v kontextu uvedeny pro:

- **Pátek** (pro **Studijní referentka** pro přijímací řízení a studium navazujících magisterských studijních programů a | studium bakalářských studijních programů v kombinované formě studia (místnost: **U51/204**) v akademickém roku **2020/2021** a **2021/2022**).

**Zdroje:**
- [***ÚŘEDNÍ HODINY:***](https://fai.utb.cz/?mdocs-file=13575#page=34)
- [***ÚŘEDNÍ HODINY:***](https://fai.utb.cz/?mdocs-file=17896#page=37)
- [***UBYTOVAC

**Reason:** Všechny uvedené informace o úředních hodinách od 13:00 - 14:30 v pátek jsou podloženy kontextem.

_t_search=1.37s, t_llm=11.25s, t_judge=5.92s_

---

## [109] FAITHFUL — Jaké jsou telefonní číslo a e-mailová adresa Filip

**Q:** Jaké jsou telefonní číslo a e-mailová adresa Filipa Beneše?

**A:** Telefonní číslo **Filipa Beneše** je **(+420) 773500330** a jeho e-mailová adresa je **ﬁlip.benes@vsb.cz**.

**Zdroje:**
- [**Státní příslušnost:** Česká republika **Datum narození:** 20/02/1983](https://fai.utb.cz/?mdocs-file=33599#page=1)
- [UTB ve Zlíně za možnost zahájit habilitační řízení v oboru Řízení strojů a procesů . Této příležitosti si | velmi vážím a považuji ji za velký závazek i čest. | V neposlední řadě bych chtěl poděkovat ](https://fai.utb.cz/?mdocs-file=33590#page=2)
- [Ing. F

**Reason:** Telefonní číslo a e-mailová adresa Filipa Beneše jsou přesně uvedeny v kontextu.

_t_search=1.54s, t_llm=7.08s, t_judge=8.05s_

---

## [110] FAITHFUL — Jaký je titul Ph.D. Filipa Beneše?

**Q:** Jaký je titul Ph.D. Filipa Beneše?

**A:** Filip Beneš má titul **Ph.D.**

**Zdroje:**
- [Ing. Filip Beneš, Ph.D.](https://fai.utb.cz/?mdocs-file=33623#page=391)
- [**Státní příslušnost:** Česká republika **Datum narození:** 20/02/1983](https://fai.utb.cz/?mdocs-file=33599#page=1)
- [Podklady ke čtvrtému bodu programu **zahájenému řízení k habilitačnímu řízení Ing. Filipa Beneše, Ph.D.** | Podklady pro habilitační řízení Ing. Filipa Beneše, Ph.D. | heslo: **benes_2025_hab** (navaz](https://fai.utb.cz/?mdocs-file=33878#page=4)
- [**komise

**Reason:** Tvrzení, že Filip Beneš má titul Ph.D., je přímo uvedeno v kontextu.

_t_search=1.42s, t_llm=4.57s, t_judge=7.94s_

---

## [111] UNFAITHFUL — Kdo vede kancelář U51/821?

**Q:** Kdo vede kancelář U51/821?

**A:** V kanceláři **U51/821** sídlí:

- **doc. Ing. Martin Sysel, Ph.D.** (docent, člen AS FAI, pracovníky ústavu počítačových a komunikačních systémů)
- **Ing. Pavel Pokorný, Ph.D.** (odborný asistent)

**Zdroje:**
- [Legislativní komise](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/organy-fakulty/akademicky-senat-fai/legislativni-komise/)
- [Supervisors](https://fai.utb.cz/en/research-and-development/ph-d-studies/supervisors/)
- [Legislative Commission](https://fai.utb.cz/en/faculty/abo

**Reason:** Odpověď uvádí, že v kanceláři U51/821 pracuje "Ing. Pavel Pokorný, Ph.D. (odborný asistent)", což není podloženo kontextem — v kontextu je Pavel Pokorný uváděn pouze v kanceláři U51/821, ale nikdy jako odborný asistent, ale vždy jako "Odborný asistent" bez jména. Navíc je v odpovědi uvedeno, že Martin Sysel je "pracovníkem ústavu počítačových a komunikačních systémů", což není v kontextu.

_t_search=1.16s, t_llm=8.76s, t_judge=13.79s_

---

## [112] PARTIAL — Jaké jsou země, ve kterých má Erasmus + program bi

**Q:** Jaké jsou země, ve kterých má Erasmus + program bilaterální smlouvy?

**A:** Na základě poskytnutého kontextu jsou země, ve kterých má Erasmus + partnerské instituce (bilaterální smlouvy), následující:

- **Belgie**
- **Bulharsko**
- **Estonsko**
- **Finsko**
- **Francie**
- **Chorvatsko**
- **Irsko**
- **Itálie**
- **Kypr**
- **Litva**
- **Maďarsko**
- **Malta**
- **Německo**
- **Nizozemí**
- **Norsko**
- **Polsko**
- **Portugalsko**
- **Španělsko**

**Zdroje:**
- [Erasmus +](https://fai.utb.cz/o-fakulte/mezinarodni-vztahy/partnerske-instituce/erasmus/)
- [***JAKÉ ZEMĚ 

**Reason:** Odpověď asistenta uvádí země, které jsou v kontextu uvedeny, ale chybí některé země, jako je Dánsko, Lotyšsko, Lucembursko, Rakousko, Rumunsko, Řecko, Slovensko, Slovinsko, Švédsko, Velká Británie, Turecko a Makedonie, které jsou v kontextu jasně uvedeny jako zapojené do programu.

_t_search=1.30s, t_llm=13.54s, t_judge=10.97s_

---

## [113] FAITHFUL — Je Intelligentní systémy s roboty povinným předmět

**Q:** Je Intelligentní systémy s roboty povinným předmětem?

**A:** Na FAI existuje více studijních programů. Upřesněte prosím, který program máte na mysli:
- Aplikovaná informatika v průmyslové automatizaci**
- Aplikovaná informatika v průmyslové automatizaci — Inteligentní systémy s roboty
- Inženýrská informatika
- Inženýrská informatika**

**Zdroje:**
- [**Studijní program: Inženýrská informatika** | **2.ročník** | **Studijní obor: Inteligentní systémy s roboty**](https://fai.utb.cz/?mdocs-file=10578#page=24)
- [**Studijní program: Inženýrská informatika** |

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.29s, t_llm=0.05s, t_judge=0.00s_

---

## [114] FAITHFUL — Jak se jmenuje předmět, ve kterém se učíme program

**Q:** Jak se jmenuje předmět, ve kterém se učíme programovat PLC?

**A:** V poskytnutém kontextu se jako název předmětu týkajícího se programování PLC uvádějí:

- **Programování PLC** (v rámci celoživotního vzdělávání)
- **Programování PLC** (v rámci studijního programu **Aplikovaná informatika v průmyslové automatizaci**)

**Zdroje:**
- [Programování PLC](https://fai.utb.cz/studium/celozivotni-vzdelavani/programovani-plc/)
- [Studijní program: **[DŮLEŽITÉ] Aplikovaná informatika v průmyslové automatizaci** | Specializace: **Inteligentní systémy s roboty** | Forma: **

**Reason:** Odpověď asistenta uvádí název předmětu "Programování PLC", který je v kontextu několikrát explicitně zmíněn v rámci různých studijních programů a formátů.

_t_search=1.39s, t_llm=7.94s, t_judge=8.47s_

---

## [115] FAITHFUL — Jaké je školné za jeden akademický rok v programu 

**Q:** Jaké je školné za jeden akademický rok v programu Informační technologie (Ph.D.)?

**A:** Školné za studijní program **Informační technologie (Ph.D.)** činí **CZK 70,000** / **academic year**.

**Zdroje:**
- [Studijní program: Informační technologie (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-phd-en/)
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd-en/)
- [Studijní program: Softwarové inženýrství — Softwarové inženýrství (Mgr.)](https://www.utb.cz/vyhledavac-oboru/informacn

**Reason:** Tvrzení o školném v programu Informační technologie (Ph.D.) je přímo uvedeno v kontextu (CZK 70,000 / academic year).

_t_search=1.45s, t_llm=5.89s, t_judge=8.26s_

---

## [116] FAITHFUL — V jakém jazyce se na fakultě aplikované informatik

**Q:** V jakém jazyce se na fakultě aplikované informatiky vyučuje studijní program Informační technologie (Ph.D.)?

**A:** Studijní program **Informační technologie (Ph.D.)** se vyučuje v **angličtině**.

**Zdroje:**
- [Studijní program: Informační technologie (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-phd-en/)
- [Studijní program: Informační technologie (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-phd/)
- [FAI otevírá přijímací řízení do bakalářského, magisterského a doktorského studia](https://fai.utb.cz/aktuality-akce/fai-otevira-1-kolo-prijimaciho-rizeni-do-bakalar

**Reason:** Tvrzení, že studijní program Informační technologie (Ph.D.) se vyučuje v angličtině, je přímo uvedeno v kontextu.

_t_search=1.42s, t_llm=5.01s, t_judge=7.63s_

---

## [117] FAITHFUL — Do kdy se rozhodne o prominutí písemné přijímačky 

**Q:** Do kdy se rozhodne o prominutí písemné přijímačky v 1. kole?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [přihlášky na jiný studijní program FAI nebo do jiné formy studia, pokud na tomto programu nebo v | této formě studia nebylo již směrné číslo také naplněno. | (7) Děkan FAI může rozhodnout o prominutí ](https://fai.utb.cz/?mdocs-file=31837#page=4)
- [přihlášky na jiný studijní program FAI nebo do jiné formy studia, pokud na tomto programu nebo v | této formě studia nebylo již směrné číslo také naplněno. | (7) Děkan FAI může rozho

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.45s, t_llm=4.45s, t_judge=0.00s_

---

## [118] FAITHFUL — Jaké je minimální množství bodů pro absolvování př

**Q:** Jaké je minimální množství bodů pro absolvování přijímací zkoušky?

**A:** Pro absolvování přijímací zkoušky platí následující minimální počty bodů v závislosti na kontextu:

*   U magisterského studia (v rámci kritérií pro absolvování a prominutí): **min. 20 bodů**.
*   U bakalářského studia (v rámci specifikace přijímací zkoušky pro obor **ITA**): **20 bodů**.
*   U bakalářského studia (v rámci specifikace přijímací zkoušky z matematiky): **20 bodů**.

**Zdroje:**
- [(1) Protože se jedná o navazující magisterský studijní program, prokazuje uchazeč své | znalosti, na 

**Reason:** Všechny uvedené informace (minimální počet bodů 20) jsou přímo podloženy kontextem pro oba studijní obory (bakalářské i magisterské).

_t_search=1.49s, t_llm=11.31s, t_judge=8.69s_

---

## [119] UNFAITHFUL — Kdy budou zveřejněna jména uchazečů přijatých s pr

**Q:** Kdy budou zveřejněna jména uchazečů přijatých s prominutím písemné přijímačky v 1. kole?

**A:** Ve **2. kole** budou přijatí uchazeči zveřejněni na úřední desce k **10. 9. 2017**.

**Zdroje:**
- [(1) Protože se jedná o navazující magisterský studijní program, prokazuje uchazeč své | znalosti, na které hodlá ve svém dalším studiu navazovat, přijímací zkouškou z oblasti | oboru, do kterého si po](https://fai.utb.cz/?mdocs-file=1259#page=5)
- [**1. kolo** přijímacího řízení. Studijní programy, které se otevřou a počty studentů | přijímaných v jednotlivých programech ve **2. kole** přijímacího

**Reason:** Odpověď uvádí datum **10. 9. 2017**, které v kontextu není zmíněno — nejnovější zmínka dat je **10. 9. 2017** v kontextu, ale v jiném kontextu je uvedeno **14. 9. 2018** nebo **11. 9. 2018**, což je v rozporu s odpovědí.

_t_search=1.48s, t_llm=6.14s, t_judge=12.21s_

---

## [120] UNFAITHFUL — Jak je rozdělen blok výuky Bakalářské práce?

**Q:** Jak je rozdělen blok výuky Bakalářské práce?

**A:** Rozdělení výuky v rámci předmětu Bakalářská práce (BP) se liší podle konkrétního studijního oboru:

Pro obory **Informační technologie v administrativě** (včetně variant **ITA** a **ITA N**) a **Informační a řídicí technologie** (**IRT - P**) je výuka v rozsahu celkem **14 hod/semestr** rozdělena na **2 výukové bloky**:
- **1. blok**: prezentace studentů, představující stav řešení BP, schválení osnovy BP, odborné i formální náležitosti písemné BP, informace o možnostech pomoci fakulty při hledán

**Reason:** Odpověď asistenta uvádí rozdílný počet hodin výuky pro obory BT - K a BT - N - P, což není podloženo kontextem, který pro tyto obory uvádí pouze rozsah cca 2-6 hod/semestr, ale nezmiňuje rozdíl mezi BT - K a BT - N - P.

_t_search=1.36s, t_llm=31.39s, t_judge=10.88s_

---

## [121] FAITHFUL — Do kdy stanoví garant oboru podmínky a termíny kon

**Q:** Do kdy stanoví garant oboru podmínky a termíny kontrolních dnů?

**A:** Podmínky a termíny kontrolních dnů stanoví garant oboru **na začátku letního semestru**.

**Zdroje:**
- [**Studijní program: Inženýrská informatika** | **3.ročník** | **Studijní obor: Inteligentní systémy s roboty**](https://fai.utb.cz/?mdocs-file=13894#page=3)
- [**Studijní program: Inženýrská informatika** | **3.ročník** | **Studijní obor: Inteligentní systémy s roboty**](https://fai.utb.cz/?mdocs-file=10578#page=25)
- [**Studijní program: Inženýrská informatika** | **3.ročník** | **Studijní o

**Reason:** Tvrzení, že garant oboru stanoví podmínky a termíny kontrolních dnů **na začátku letního semestru**, je přímo uvedeno v kontextu.

_t_search=1.31s, t_llm=4.97s, t_judge=8.15s_

---

## [122] FAITHFUL — Jaké je minimální množství disciplín student si mu

**Q:** Jaké je minimální množství disciplín student si musí absolvovat během studia?

**A:** Pro studijní programy uvedené v kontextu platí, že student si volí minimálně **jednu** z nabízených disciplín sportovních aktivit, přičemž během studia musí alespoň v jednom semestru absolvovat **plavání**.

**Zdroje:**
- [**Studijní program: Aplikovaná informatika v průmyslové automatizaci** | **2.ročníkSpecializace: Průmyslová automatizace Bc** | **Forma studia: prezenční** (bakalářský)](https://fai.utb.cz/?mdocs-file=17803#page=40)
- [Studijní program: Inženýrská informatika | 2.ročník | Stud

**Reason:** Odpověď asistenta správně uvádí, že student si musí volit minimálně jednu disciplínu a musí absolvovat plavání, což je přímo uvedeno v kontextu.

_t_search=1.31s, t_llm=7.45s, t_judge=8.86s_

---

## [123] FAITHFUL — Jaké fondy zajišťují stipendia pro studenty ve Fak

**Q:** Jaké fondy zajišťují stipendia pro studenty ve Fakultě aplikované informatiky UTB ve Zlíně?

**A:** Pro studenty zahraniční v anglických programech na FAI jsou stipenda zajištěna z těchto zdrojů:

- v prvním akademickém roce studia je stipendium vypláceno z **interního fondu na podporu internacionalizace**, který je součástí **Institucionálního plánu Univerzity Tomáše Bati ve Zlíně**;
- ve druhém a dalším akademickém roce studia je stipendium vypláceno z **prostředků stipendijního fondu FAI**.

Všechna stipendia hrazena z **příspěvku** (**18 odst. 2 písm. a) zákona**), nebo **dotace** (**18 od

**Reason:** Všechny uvedené informace o zdrojích stipendií (interní fond na podporu internacionalizace, stipendijní fond FAI, příspěvek, dotace, stipendijní fond podle zákona) jsou přímo podloženy kontextem.

_t_search=1.48s, t_llm=17.41s, t_judge=9.46s_

---

## [124] FAITHFUL — Jaký je název programu, který umožňuje uskutečňova

**Q:** Jaký je název programu, který umožňuje uskutečňovat odborné stáže studentů?

**A:** Odborné stáže studentů jsou uskutečňovány prostřednictvím programu **Erasmus Plus**.

**Zdroje:**
- [uskutečňovány prostřednictvím programu Erasmus Plus a jsou zaměřeny do různých aplikačních oblastí informatiky. | University of Maribor, Slovinsko | Spolupráce v oblasti odborných stáží, v oblasti výv](https://fai.utb.cz/?mdocs-file=14007#page=52)
- [**Možnost výjezdů studentů v rámci programu ERASMUS** | **Odborné stáže doktorandů** | **Vzájemná výměna akademických pracovníků pro účely**](https:

**Reason:** Tvrzení, že odborné stáže studentů jsou uskutečňovány prostřednictvím programu Erasmus Plus, je přímo podloženo kontextem.

_t_search=1.36s, t_llm=4.71s, t_judge=7.78s_

---

## [125] FAITHFUL — Jaký je název programu, který navazuje tematicky n

**Q:** Jaký je název programu, který navazuje tematicky na magisterský obor Automatické řízení a informatika?

**A:** Název programu, který navazuje tematicky na magisterský obor Automatické řízení a informatika, je **Automatické řízení a informatika (Ph.D.)**.

**Zdroje:**
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd/)
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd-en/)
- [Studijní program Inženýrská informatika, studijní obor Automa

**Reason:** Tvrzení, že název programu navazujícího na magisterský obor Automatické řízení a informatika je **Automatické řízení a informatika (Ph.D.)**, je přímo podloženo kontextem.

_t_search=1.40s, t_llm=5.97s, t_judge=9.14s_

---

## [126] FAITHFUL — Kde najdu informace o předmětech, které se můžete 

**Q:** Kde najdu informace o předmětech, které se můžete těšit během studia programu Automatické řízení a informatika (Ph.D.)?

**A:** Informace o předmětech, na které se můžete těšit během studia programu **Automatické řízení a informatika (Ph.D.)**, naleznete na adrese: https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd/.

**Zdroje:**
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd/)
- [Studijní program: Automatické řízení a informatika (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/automaticke-rizeni-a-informatika-phd-

**Reason:** Odpověď asistenta správně uvádí odkaz, kde je možné najít informace o předmětech, což je uvedeno v kontextu.

_t_search=1.41s, t_llm=7.74s, t_judge=7.55s_

---

## [127] FAITHFUL — Který den v týdnu je uveden v seznamu jako datum p

**Q:** Který den v týdnu je uveden v seznamu jako datum programu BTSM-Ing?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [Termíny kontrolních dnů v rámci předmětu Bakalářská/Diplomová práce](https://fai.utb.cz/student/statni-zaverecne-zkousky/bakalarske-a-diplomove-prace-bp-dp/terminy-kontrolnich-dnu-v-ramci-predmetu-bakalarska-diplomova-prace/)
- [Studijní program Bezpečnostní technologie, systémy a management](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/temata-disertacnich-praci/studijni-program-bezpecnostni-technologie-systemy-a-management/)
-

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.02s, t_llm=3.55s, t_judge=0.00s_

---

## [128] FAITHFUL — V jakém období probíhá výuka v závěrečných ročnící

**Q:** V jakém období probíhá výuka v závěrečných ročnících bakalářského a magisterského studia?

**A:** Pro výuku v závěrečných ročnících bakalářského a magisterského studia jsou v poskytnutém kontextu uvedena následující období pro různé akademické roky:

- akademický rok **2016/2017**: **8. 2. 2016** - **30. 4. 2016**
- akademický rok **2017/2018**: **6. 2. 2017** - **29. 4. 2017**
- akademický rok **2018/2019**: **5. 2. 2018** - **28. 4. 2018**
- akademický rok **2019/2020**:
    - **4. 2. 2019** - **27. 4. 2019**
    - **7. 2. 2020** - **2. 5. 2020**
- akademický rok **2020/2021**: **5. 2. 202

**Reason:** Všechny uvedené období pro výuku v závěrečných ročnících bakalářského a magisterského studia jsou přesně podložené kontextem.

_t_search=1.30s, t_llm=36.01s, t_judge=10.65s_

---

## [129] FAITHFUL — Do kdy probíhá předběžný zápis pro ZS ak. roku 201

**Q:** Do kdy probíhá předběžný zápis pro ZS ak. roku 2019/2020?

**A:** Předběžný zápis pro ZS ak. roku **2019/2020** pro studenty kombinované formy studia probíhá v období **19. 8. 2019** – **25. 8. 2019**.

**Zdroje:**
- [Časový plán výuky a akcí spojených s výukou na FAI UTB ve Zlíně](https://fai.utb.cz/?mdocs-file=13285#page=1)
- [Předběžné zápisy předmětů a zápisy do vyšších ročníků pro akademický rok 2019/2020](https://fai.utb.cz/aktuality-akce/predbezne-zapisy-predmetu-a-zapisy-do-vyssich-rocniku-pro-akademicky-rok-2019-2020/)
- [řádu Univerzity Tomáše Bati v

**Reason:** Odpověď asistenta správně uvádí období 19. 8. 2019 – 25. 8. 2019 pro předběžný zápis pro ZS ak. roku 2019/2020 pro studenty kombinované formy studia, což je přímo uvedeno v kontextu.

_t_search=1.40s, t_llm=7.90s, t_judge=10.60s_

---

## [130] FAITHFUL — Kdo vede oborovou radu DSP?

**Q:** Kdo vede oborovou radu DSP?

**A:** Pro obory **Inženýrská informatika**, **Informační technologie**, **Automatické řízení a informatika** a **Bezpečnostní technologie, systémy a management** je období členové oborové rady stanoveno od **17. 10. 2022** do **31. 08. 2026**.

V kontextu jsou uvedeni následující informace týkající se vedení:
- Předsedou oborové rady DSP byl zvolen **prof. Prokop** (podle zápisu ze dne **26. 11. 2022**).
- V rámci dokumentu o složení oborové rady DSP "Inženýrská informatika" je uveden jako předseda **

**Reason:** Všechny uvedené informace o předsedovi oborové rady DSP (prof. Prokop) jsou podloženy kontextem, konkrétně zápisem ze zasedání z 26. 11. 2022 a informacemi z webové stránky o složení oborové rady DSP "Inženýrská informatika".

_t_search=1.01s, t_llm=15.45s, t_judge=10.84s_

---

## [131] FAITHFUL — Kdo je webmistrem v Promotion Department?

**Q:** Kdo je webmistrem v Promotion Department?

**A:** Webmistrem v **Promotion Department** je **Ing. Aleš Komínek**.

**Zdroje:**
- [Promotion Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/promotion-department/)
- [Contact](https://fai.utb.cz/en/faculty/promotion/contact/)
- [Sitemap](https://fai.utb.cz/en/sitemap/)
- [Promotion](https://fai.utb.cz/en/faculty/promotion/)
- [Oddělení propagace](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/celofakultni-pracoviste/oddeleni-propagace/)

**Reason:** Tvrzení, že webmistrem v Promotion Department je Ing. Aleš Komínek, je podloženo kontextem, který uvádí jeho funkci a kontaktní údaje.

_t_search=1.07s, t_llm=4.32s, t_judge=6.98s_

---

## [132] FAITHFUL — Kdo je ředitelem Ústavu informatiky a umělé inteli

**Q:** Kdo je ředitelem Ústavu informatiky a umělé inteligence?

**A:** Ředitelem **Ústavu informatiky a umělé inteligence** je **prof. Mgr. Roman Jašek, Ph.D.** (v některých dokumentech uváděn i jako **prof. Mgr. Roman Jašek, Ph.D., DBA** nebo **doc. Mgr. Roman Jašek, Ph.D.**).

**Zdroje:**
- [Ústav informatiky a umělé inteligence](https://fai.utb.cz/?mdocs-file=20728#page=5)
- [## 7 Ústav informatiky a umělé inteligence](https://fai.utb.cz/?mdocs-file=12025#page=26)
- [Ústav informatiky a umělé inteligence](https://fai.utb.cz/?mdocs-file=17896#page=5)
- [Ústav inf

**Reason:** Všechny uvedené informace o řediteli Ústavu informatiky a umělé inteligence (prof. Mgr. Roman Jašek, Ph.D., včetně jeho alternativních označení jako prof. Mgr. Roman Jašek, Ph.D., DBA nebo doc. Mgr. Roman Jašek, Ph.D.) jsou podložené kontextem.

_t_search=1.38s, t_llm=8.79s, t_judge=11.03s_

---

## [133] FAITHFUL — Jak se jmenuje tajemník Fakulty aplikované informa

**Q:** Jak se jmenuje tajemník Fakulty aplikované informatiky UTB ve Zlíně?

**A:** V poskytnutém kontextu není uvedeno jméno tajemníka celé Fakulty aplikované informatiky UTB ve Zlíně.

V dokumentech je však zmíněn **Ing. Karel Perůtka, Ph.D.**, který zastává funkci **tajemníka ústavu** (**Ústav řízení procesů**).

**Zdroje:**
- [Člen a tajemník komisí SZZ Bc. a Mgr. oborů na Fakultě aplikované | informatiky UTB ve Zlíně od jejího počátku | Fakultní rozvrhář na Fakultě aplikované informatiky UTB ve Zlíně - od (bakalářský)](https://fai.utb.cz/?mdocs-file=15748#page=38)
- [Člen 

**Reason:** Odpověď správně uvádí, že jméno tajemníka celé fakulty není v kontextu uvedeno, a zároveň správně identifikuje Ing. Karel Perůtka, Ph.D. jako tajemníka ústavu, což je podloženo informacemi z kontextu.

_t_search=1.39s, t_llm=8.38s, t_judge=10.38s_

---

## [134] PARTIAL — Kdo je ředitelem Ústavu bezpečnostního inženýrství

**Q:** Kdo je ředitelem Ústavu bezpečnostního inženýrství?

**A:** Ředitelem Ústavu bezpečnostního inženýrství je **Ing. Jan Valouch, Ph.D.** (v některých zdrojích je uveden i **doc. Mgr. Milan Adámek, Ph.D.**).

**Zdroje:**
- [## 11 Ústav bezpečnostního inženýrství](https://fai.utb.cz/?mdocs-file=27627#page=107)
- [## 7.5 Ústav bezpečnostního inženýrství](https://fai.utb.cz/?mdocs-file=33977#page=23)
- [## 7.5 Ústav bezpečnostního inženýrství](https://fai.utb.cz/?mdocs-file=33901#page=23)
- [## 11 Ústav bezpečnostního inženýrství](https://fai.utb.cz/?mdocs-fil

**Reason:** Tvrzení, že "v některých zdrojích je uveden i doc. Mgr. Milan Adámek, Ph.D." jako ředitel, není podložené kontextem — Milan Adámek je vždy uveden jako zástupce ředitele nebo docent, nikoli jako ředitel.

_t_search=1.40s, t_llm=6.95s, t_judge=10.11s_

---

## [135] FAITHFUL — Jaký je odborný zájem Ing. Lubomíra Mackúa, Ph.D.?

**Q:** Jaký je odborný zájem Ing. Lubomíra Mackúa, Ph.D.?

**A:** Odborné zájmy **Ing. Lubomíra Macků, Ph.D.** jsou:

- modelování a simulace technologických procesů
- simulace a řízení zpracovatelských procesů
- nestabilní systémy a jejich řízení
- elektronika, mikroelektronika a její aplikace

**Zdroje:**
- [Ing. Lubomír Macků, Ph.D.](https://fai.utb.cz/contacts/ing-lubomir-macku-ph-d/)
- [Ing. Lubomír Macků, Ph.D.](https://fai.utb.cz/en/contacts/ing-lubomir-macku-ph-d-2/)
- [**Studijní program: Inženýrská informatika** | **Obor: Inženýrská informatika** | H

**Reason:** Všechny uvedené odborné zájmy Ing. Lubomíra Macků, Ph.D. jsou přímo uvedeny v kontextu.

_t_search=1.47s, t_llm=7.76s, t_judge=7.31s_

---

## [136] FAITHFUL — Jaký je název soutěže, kde uspěli studenti FAI?

**Q:** Jaký je název soutěže, kde uspěli studenti FAI?

**A:** Název soutěže, kde uspěli studenti FAI, je **STOČ** (Studentské tvůrčí a odborné činnosti).

**Zdroje:**
- [Studenti FAI uspěli se svými pracemi na soutěži STOČ 2023 v Ostravě](https://fai.utb.cz/aktuality-akce/studenti-fai-uspeli-se-svymi-pracemi-na-soutezi-stoc-2023-v-ostrave/)
- [Studenti FAI ovládli stupně vítězů na soutěži STOČ 2025 v Ostravě](https://fai.utb.cz/aktuality-akce/studenti-fai-ovladli-stupne-vitezu-na-soutezi-stoc-2025-v-ostrave/)
- [Studenti Fakulty aplikované informatiky s po

**Reason:** Tvrzení, že název soutěže je **STOČ** (Studentské tvůrčí a odborné činnosti), je plně podloženo kontextem, který uvádí tento název v několika zdrojích.

_t_search=1.38s, t_llm=5.16s, t_judge=8.60s_

---

## [137] FAITHFUL — Kdy se konal již 27.ročník mezinárodní soutěže STO

**Q:** Kdy se konal již 27.ročník mezinárodní soutěže STOČ?

**A:** 27. ročník mezinárodní soutěže Studentské tvůrčí a odborné činnosti STOČ proběhl dne **26. dubna 2023**.

**Zdroje:**
- [Studenti FAI uspěli se svými pracemi na soutěži STOČ 2023 v Ostravě](https://fai.utb.cz/aktuality-akce/studenti-fai-uspeli-se-svymi-pracemi-na-soutezi-stoc-2023-v-ostrave/)
- [- Rozvoj výzkumně zaměřených studijních programů na FAI ESF Ph.D. | projekt, FAI odpovědný řešitel. | ***Prod. Chramcov***](https://fai.utb.cz/?mdocs-file=2485#page=3)
- [ročník mezinárodní soutěže předa

**Reason:** Tvrzení, že 27. ročník mezinárodní soutěže STOČ proběhl 26. dubna 2023, je přímo uvedeno v kontextu.

_t_search=1.37s, t_llm=6.06s, t_judge=8.25s_

---

## [138] FAITHFUL — Jaké firmy se zasedly do odborných hodnotících pan

**Q:** Jaké firmy se zasedly do odborných hodnotících panelů v jednotlivých sekcích?

**A:** Do odborných hodnotících panelů v jednotlivých sekcích se zasedli zástupci firem:

- **ABB**
- **NXP**
- **Pantek**
- **Elvac**
- **Oltis Group**
- **Ingeteam**
- **SVMtech**

**Zdroje:**
- [Tentokrát byla soutěž bakalářských studijních oborů Dne 17. dubna 2018 proběhl | organizována spřátelenou Fakultou přihlášeno celkem 536 uchazečů, v prostorách rektorátu slavnostní | strojní VŠB-TU v ](https://fai.utb.cz/?mdocs-file=10500#page=1)
- [ročník mezinárodní soutěže předali hodnotné ceny. programát

**Reason:** Všechny uvedené firmy (ABB, NXP, Pantek, Elvac, Oltis Group, Ingeteam, SVMtech) jsou v kontextu explicitně zmíněny jako firmy, jejichž zástupci zasedli do odborných hodnotících panelů.

_t_search=1.51s, t_llm=7.94s, t_judge=9.52s_

---

## [139] FAITHFUL — Jazyk výuky v programu Softwarové inženýrství je?

**Q:** Jazyk výuky v programu Softwarové inženýrství je?

**A:** Jazyk výuky v programu **Softwarové inženýrství (Bc.)** je **Angličtina**.

**Zdroje:**
- [Studijní program: Softwarové inženýrství (Bc.)](https://www.utb.cz/vyhledavac-oboru/softwarove-inzenyrstvi-bc-en/)
- [Studijní program: Softwarové inženýrství (Bc.)](https://www.utb.cz/vyhledavac-oboru/softwarove-inzenyrstvi-bc/)
- [**Studijní program: Softwarové inženýrství 1.ročník** | **Forma studia: prezenční Bc** | **Akademický rok: 2024/2025** (bakalářský)](https://fai.utb.cz/?mdocs-file=31138#page=1

**Reason:** Tvrzení, že jazyk výuky v programu Softwarové inženýrství (Bc.) je angličtina, je přímo uvedeno v kontextu.

_t_search=1.34s, t_llm=5.02s, t_judge=8.26s_

---

## [140] FAITHFUL — Jaký je název programu s kódem N1032A020003?

**Q:** Jaký je název programu s kódem N1032A020003?

**A:** Název studijního programu s kódem **N1032A020003** je **Bezpečnostní technologie, systémy a management**.

**Zdroje:**
- [**KÓD Studijní program Titul Jazyk** | **Délka** | Specializace Forma](https://fai.utb.cz/?mdocs-file=30704#page=24)
- [**KÓD Studijní program Titul Jazyk** | **Délka** | Specializace Forma](https://fai.utb.cz/?mdocs-file=31072#page=24)
- [**Akreditované studijní programy** B0613A140020-Softwarové inženýrství 378 0 0 378 | B0613A140021-Software Engineering 19 0 0 19 **Název s

**Reason:** Název studijního programu s kódem N1032A020003 je ve všech relevantních zdrojích uveden jako "Bezpečnostní technologie, systémy a management".

_t_search=1.36s, t_llm=6.03s, t_judge=8.92s_

---

## [141] FAITHFUL — Do kdy probíhá kroužkový a doplňující předzápis pr

**Q:** Do kdy probíhá kroužkový a doplňující předzápis pro letní semestr AR 2021/2022?

**A:** Kroužkový a doplňující předzápis pro letní semestr AR **2021/2022** pro studenty kombinované formy studia probíhá do **23. 1. 2022 23:59 hodin**.

**Zdroje:**
- [Kroužkový a doplňující předzápis pro letní semestr (dále jen „LS“) AR 2021/2022 pro studenty kombinované formy studia. (14.1.2022 - 23.1.2022)](https://fai.utb.cz/kalendar/krouzkovy-a-doplnujici-predzapis-pro-letni-semestr-dale-jen-ls-ar-2021-2022-pro-studenty-kombinovane-formy-studia/)
- [jen UTB ) ve studijních programech bakalářského

**Reason:** Odpověď asistenta uvádí správný termín kroužkového a doplňujícího předzápisu pro letní semestr AR 2021/2022 (do 23. 1. 2022 23:59 hodin), což je přímo uvedeno v kontextu.

_t_search=1.31s, t_llm=8.19s, t_judge=11.14s_

---

## [142] FAITHFUL — Jaký je název studijního programu, který navštěvuj

**Q:** Jaký je název studijního programu, který navštěvuje Ing. Jakub Husár?

**A:** Ing. Jakub Husár studuje v programu **Automatické řízení a informatika**.

**Zdroje:**
- [Jméno studenta *Název práce* Studijní program Rok | (obor) | *Diplomové práce*](https://fai.utb.cz/?mdocs-file=15719#page=2)
- [Přehled absolventů doktorského studia](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/prehled-absolventu-doktorskeho-studia/)
- [**Studijní program: Inženýrská informatika** | **Studijní obor: Automatické řízení a informatika** | HUSÁR, J.: Matematické modelování methanolýzy tuků a 

**Reason:** Název studijního programu **Automatické řízení a informatika**, který navštěvuje Ing. Jakub Husár, je uveden v kontextu.

_t_search=1.48s, t_llm=4.79s, t_judge=8.37s_

---

## [143] FAITHFUL — Jaký je počet kreditů pro pokračování v bakalářské

**Q:** Jaký je počet kreditů pro pokračování v bakalářském studiu po prvním roce?

**A:** Podmínkou pro pokračování ve studiu po ukončení prvního roku studia v bakalářském studijním programu je získání **alespoň 30 kreditů z povinných a povinně volitelných předmětů zapsaných v prvním roce studia**.

**Zdroje:**
- [*Bakalářský studijní program* | (3) V souladu s dokumentací uvedenou ve studijním plánu v IS/STAG je podmínkou pro | pokračování ve studiu po ukončení prvního roku studia v bakalářském studijním progr](https://fai.utb.cz/?mdocs-file=21358#page=6)
- [***PODMÍNKY PRO POKRAČOV

**Reason:** Odpověď asistenta správně uvádí, že podmínkou pro pokračování ve studiu po prvním roce je získání alespoň 30 kreditů z povinných a povinně volitelných předmětů, což je přímo uvedeno v kontextu.

_t_search=1.39s, t_llm=7.17s, t_judge=9.40s_

---

## [144] FAITHFUL — Co se stane studentovi, který nezíská požadovaný p

**Q:** Co se stane studentovi, který nezíská požadovaný počet kreditů po druhém roce?

**A:** Pokud student nezíská požadovaný počet kreditů po ukončení druhého roku studia (minimálně **80 kreditů** z povinných a povinně volitelných předmětů zapsaných v **1. a 2. roce studia**, přičemž musí mít splněny všechny povinnosti z **1. ročníku**), bude mu studentovi ukončeno studium dle **56 odst. l písm. b)** zákona.

**Zdroje:**
- [předměty přednostně 2. ročníku (dle aktuálního studijního plánu pro daný studijní program) do | maximálního počtu 75 zapsaných kreditů. | Při dosažení méně než 30 k

**Reason:** Všechny tvrzení odpovědi (ukončení studia dle 56 odst. l písm. b) zákona, požadavek 80 kreditů z 1. a 2. ročníku, splnění povinností z 1. ročníku) jsou přímo podložená kontextem.

_t_search=1.55s, t_llm=9.88s, t_judge=9.80s_

---

## [145] FAITHFUL — Do kterého roku lze registrovat předměty v případě

**Q:** Do kterého roku lze registrovat předměty v případě splnění podmínek pro pokračování ve studiu po prvním roce?

**A:** Na FAI existuje více studijních programů. Upřesněte prosím, který program máte na mysli:
- Aplikovaná informatika v průmyslové automatizaci — Inteligentní systémy s roboty
- Aplikovaná informatika v průmyslové automatizaci — Průmyslová automatizace
- Automatické řízení a informatika
- Automatické řízení a informatika v průmyslu 4.0
- Bezpečnostní technologie, systémy a management
- Bezpečnostní technologie, systémy a management — Bezpečnostní management
- Bezpečnostní technologie, systémy a mana

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.37s, t_llm=0.07s, t_judge=0.00s_

---

## [146] FAITHFUL — Kdo je předsedou AS FAI podle rozdělovníku?

**Q:** Kdo je předsedou AS FAI podle rozdělovníku?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [# Zpráva o činnosti](https://fai.utb.cz/?mdocs-file=24025#page=1)
- [# Zpráva o činnosti](https://fai.utb.cz/?mdocs-file=13417#page=1)
- [# Zpráva o činnosti](https://fai.utb.cz/?mdocs-file=6334#page=1)
- [*Strana* 2 *(celkem* 3*) Zapis09-03-37_ustavujici*](https://fai.utb.cz/?mdocs-file=2725#page=2)
- [20. 6. 2024 byl zapsán do magisterského studijního programu a zařazen zpět mezi členy AS FAI. | *Bc. Dominik Machalík* úspěšně 

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.41s, t_llm=4.62s, t_judge=0.00s_

---

## [147] FAITHFUL — Kdo vede studijní oddělení?

**Q:** Kdo vede studijní oddělení?

**A:** Studijní oddělení vede **Ing. Radomír Chlup**.

**Zdroje:**
- [Ing. Radomír Chlup **programů v prezenční formě studia** | e-mail: chlup@utb.cz Eva Buchtová | místnost: U51/303 e-mail: buchtova@utb.cz (navazující magisterský)](https://fai.utb.cz/?mdocs-file=9502#page=6)
- [**Studijní referentka** pro přijímací řízení a studium navazujících magisterských studijních programů a | studium bakalářských studijních programů v kombinované formě studia (místnost: U51/204) | **St](https://fai.utb.cz/?mdocs

**Reason:** Tvrzení, že studijní oddělení vede Ing. Radomír Chlup, je přímo uvedeno v kontextu.

_t_search=1.26s, t_llm=4.63s, t_judge=7.69s_

---

## [148] FAITHFUL — Jak se jmenuje vedoucí projektu BERABOT?

**Q:** Jak se jmenuje vedoucí projektu BERABOT?

**A:** Vedoucí projektu **BERABOT** je **prof. Mgr. Roman Jašek, Ph.D., DBA.**

**Zdroje:**
- [BERABOT, robot chránící rajčata, dostává svou podobu](https://fai.utb.cz/aktuality-akce/berabot-robot-chranici-rajcata-dostava-svou-podobu/)
- [BERABOT, robot chránící rajčata, dostává svou podobu](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/ustav-informatiky-a-umele-inteligence/tvurci-cinnost/resene-projekty/berabot-robot-chranici-rajcata-dostava-svou-podobu/)
- [Patnácté výročí založení

**Reason:** Tvrzení, že vedoucím projektu BERABOT je prof. Mgr. Roman Jašek, Ph.D., DBA, je přímo podloženo kontextem.

_t_search=1.47s, t_llm=4.86s, t_judge=7.86s_

---

## [149] FAITHFUL — Jak se jmenuje divize zlínského holdingu NWT a.s.,

**Q:** Jak se jmenuje divize zlínského holdingu NWT a.s., která spolupracuje s fakultou?

**A:** Divize zlínského holdingu **NWT a.s.**, která spolupracuje s fakultou, se jmenuje **Efektivní ICT**.

**Zdroje:**
- [Milí absolventi, končící akademická rok byl sice náročný, ale](https://www.utb.cz/?mdocs-file=49287#page=1)
- [Spolupráce](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/ustav-rizeni-procesu/spoluprace/)
- [45 prací studentů ze tří vysokých bakalářských studijních programů ve velkoplošných sklenících, | škol (VŠB TU Ostrava, TU přihlášeno celkem 897 uchazečů, upo

**Reason:** Tvrzení, že divize zlínského holdingu NWT a.s., která spolupracuje s fakultou, se jmenuje "Efektivní ICT", je přímo podloženo kontextem.

_t_search=1.42s, t_llm=5.56s, t_judge=8.48s_

---

## [150] PARTIAL — Kdy je odevzdání diplomové a bakalářské práce nejp

**Q:** Kdy je odevzdání diplomové a bakalářské práce nejpozději?

**A:** Termín odevzdání bakalářské a diplomové práce se liší podle akademického roku:

*   **Akademický rok 2025/2026**: **květen - červen 2026** (nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**)).
*   **Akademický rok 2024/2025**: **květen - červen 2025** (nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**)).
*   **Akademický rok 2022/2023**: **květen - červen 2023** (nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ

**Reason:** Odpověď obsahuje nepodložený detail – uvádí "Akodeimický rok 2020/2021", což je pravopisná chyba ("Akodeimický" místo "Akademický"), která v kontextu není.

_t_search=1.39s, t_llm=44.19s, t_judge=10.88s_

---

## [151] FAITHFUL — Kolik bodů má průměr za předmět Elektronické bezp.

**Q:** Kolik bodů má průměr za předmět Elektronické bezp. systémy?

**A:** Pro předmět **Elektronické bezp. systémy** jsou v poskytnutém kontextu uvedeny různé hodnoty průměru v závislosti na akademickém roce a typu hodnocení:

*   Akademický rok **2020/2021**: průměr **4,00**.
*   Akademický rok **2015/2016**:
    *   Celkové hodnocení: **3,57**.
    *   Hodnocení přednášek: **4,11**.
    *   Hodnocení přednášek (další záznam): **4,50**.
    *   Hodnocení cvičení: **3,17**.
    *   Hodnocení semináře (laboratoře) (prezenční forma): **4,28**.
    *   Hodnocení semináře

**Reason:** Všechny uvedené hodnoty průměru pro předmět "Elektronické bezp. systémy" jsou správně odvozeny z kontextu a odpovídají záznamům v různých zdrojích.

_t_search=1.36s, t_llm=23.55s, t_judge=11.38s_

---

## [152] FAITHFUL — Jaký je počet přijatých studentů do studijního obo

**Q:** Jaký je počet přijatých studentů do studijního oboru Informační a řídicí technologie?

**A:** V poskytnutém kontextu jsou uvedeny následující údaje o počtu přijatých studentů pro studijní obor **Informační a řídicí technologie**:

*   pro akademický rok **2010/2011** (Bc. obor): **183** studentů.
*   v rámci výsledků přijímacího řízení (bez uvedení roku): **70** (forma **P**).
*   v rámci výsledků přijímacího řízení (bez uvedení roku): **67** (forma **K**).

**Zdroje:**
- [**akademický rok 2010/2011 pro bakalářský studijní program Inženýrská informatika.** | Návrh směrnice vychází ze smě

**Reason:** Všechny uvedené čísla (183, 70, 67) jsou přímo podloženy kontextem, kde jsou uvedeny výsledky přijímacího řízení pro studijní obor Informační a řídicí technologie.

_t_search=1.34s, t_llm=11.87s, t_judge=9.80s_

---

## [153] FAITHFUL — Jaký je titul doktorského studia doc. Radek Šilhav

**Q:** Jaký je titul doktorského studia doc. Radek Šilhavý, Ph.D.?

**A:** V poskytnutém kontextu není uvedena informace o titulu doktorského studia, který **doc. Ing. Radek Šilhavý, Ph.D.** získal.

**Zdroje:**
- [doc. Ing. Radek Šilhavý, Ph.D.](https://fai.utb.cz/contacts/doc-ing-radek-silhavy-ph-d/)
- [doc. Ing. Radek Šilhavý, Ph.D.](https://fai.utb.cz/en/contacts/doc-ing-radek-silhavy-ph-d-2/)
- [Přehled absolventů doktorského studia](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/prehled-absolventu-doktorskeho-studia/)
- [konzultant v doktorském studijním programu 

**Reason:** Odpověď asistenta správně uvádí, že v kontextu není uvedena informace o titulu doktorského studia doc. Ing. Radek Šilhavý, Ph.D., což odpovídá skutečnosti, neboť žádný z poskytnutých zdrojů titul doktorského studia tohoto osobu neuvádí.

_t_search=1.38s, t_llm=5.81s, t_judge=9.98s_

---

## [154] PARTIAL — Jaké jsou oblasti, ve kterých se specializuje doc.

**Q:** Jaké jsou oblasti, ve kterých se specializuje doc. Radek Šilhavý?

**A:** **doc. Ing. Radek Šilhavý, Ph.D.** se specializuje v následujících oblastech:

**Vědecko-výzkumná činnost:**
- experimentální softwarové a systémové inženýrství
- výpočetní metody odhadování projektů
- elektronické volební systémy
- analýza a návrh informačních systémů
- využití a možnosti elektronických služeb a komunikací ve státní správě, vzdělávání, výzkumu
- metody strojového učení a jejich aplikace do plánování softwarových projektů
- metody odhadování složitosti a vývojového úsilí při plá

**Reason:** Odpověď obsahuje informaci o "metodách strojového učení a jejich aplikací do plánování softwarových projektů" a "metodách odhadování složitosti a vývojového úsilí při plánování softwarových projektů", které jsou v kontextu uvedeny pouze v anglickém zdroji, ale ne v českém, což může být považováno za drobný nepodložený detail.

_t_search=1.41s, t_llm=16.68s, t_judge=10.59s_

---

## [155] UNFAITHFUL — Do konce kterého roku 2023 musí být uzávřeny všech

**Q:** Do konce kterého roku 2023 musí být uzávřeny všechny studijní povinnosti, bakalářských a magisterských studijních programů?

**A:** Všechny studijní povinnosti bakalářských a magisterských studijních programů musí být uzávřeny do konce roku **2023**.

**Zdroje:**
- [programech bakalářského a magisterského studia na Fakultě aplikované informatiky (dále jen FAI ) a | navazuje na Rozhodnutí rektora č. 4/2023 - Rámcový časový plán výuky na UTB ve Zlíně pro akademický](https://fai.utb.cz/?mdocs-file=27162#page=1)
- [jen UTB ) ve studijních programech bakalářského a magisterského studia na Fakultě | aplikované informatiky (dále je

**Reason:** Odpověď uvádí, že všechny studijní povinnosti musí být uzavřeny do konce roku 2023, ale kontext jasně ukazuje, že termín uzavření studijních povinností je do konce září 2023, nikoli do konce roku 2023.

_t_search=1.36s, t_llm=5.95s, t_judge=10.27s_

---

## [156] FAITHFUL — Jaké jsou jména dvou osob jmenovaných na obor Říze

**Q:** Jaké jsou jména dvou osob jmenovaných na obor Řízení strojů a procesů v roce 2025?

**A:** V roce **2025** byly na obor **Řízení strojů a procesů** jmenovány tyto dvě osoby:

- **doc. Ing. Martin Adámek, Ph.D.**
- **doc. Ing. Milan Navrátil, Ph.D.**

**Zdroje:**
- [Ukončená řízení](https://fai.utb.cz/veda-a-vyzkum/habilitacni-rizeni-a-rizeni-ke-jmenovani-profesorem/ukoncena-rizeni/)
- [**informatiky usnesla na návrhu jmenovat Ing. Pavla Stašu, Ph.D. docentem v oboru Řízení strojů a** | **procesů a postoupit návrh na jmenování rektorovi UTB ve Zlíně.** | Výsledek hlasování VR FAI: (n](

**Reason:** Jména **doc. Ing. Martin Adámek, Ph.D.** a **doc. Ing. Milan Navrátil, Ph.D.** jsou uvedena v kontextu jako osoby jmenované na obor Řízení strojů a procesů v roce 2025.

_t_search=1.49s, t_llm=7.67s, t_judge=9.76s_

---

## [157] FAITHFUL — Do kterého data byl jmenován doc. RNDr. Alžbeta Mi

**Q:** Do kterého data byl jmenován doc. RNDr. Alžbeta Michalíková, PhD.?

**A:** doc. RNDr. Alžbeta Michalíková, PhD. byla jmenována dne **1. července 2025**.

**Zdroje:**
- [Ukončená řízení](https://fai.utb.cz/veda-a-vyzkum/habilitacni-rizeni-a-rizeni-ke-jmenovani-profesorem/ukoncena-rizeni/)
- [Předseda/člen Oborové rady doktorského studijního programu 2 HB (1 HB) / funkční období 0 0 | Předseda/člen Rady studijního Bc., Mgr. programu 1 HB (0,5 HB) / funkční období 0 0,0 | Předseda/člen mezi](https://fai.utb.cz/?mdocs-file=32269#page=4)
- [pro obor Aplikovaná informatika |

**Reason:** Tvrzení, že doc. RNDr. Alžbeta Michalíková, PhD. byla jmenována dne 1. července 2025, je přímo podloženo kontextem z tabulky v prvním zdroji.

_t_search=1.48s, t_llm=5.41s, t_judge=8.80s_

---

## [158] FAITHFUL — Do kdy je akreditace programu Ing. - Software Engi

**Q:** Do kdy je akreditace programu Ing. - Software Engineering platná?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [**Akreditované studijní programy** B0613A140020-Softwarové inženýrství 378 0 0 378 | B0613A140021-Software Engineering 19 0 0 19 **Název studijního programu Kód Stand. doba studia Forma Titul** B0688A](https://fai.utb.cz/?mdocs-file=33901#page=11)

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.35s, t_llm=4.48s, t_judge=0.00s_

---

## [159] FAITHFUL — Do kterého ročníku patří předmět "State Final Exam

**Q:** Do kterého ročníku patří předmět "State Final Examinations"?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [Bachelor s degree programme: Software Engineering | ## Information and communication systems | ## Subject compulsory](https://fai.utb.cz/?mdocs-file=29818#page=1)
- [## in the Bachelor s degree programme | ## Aplikovaná informatika v prumyslové automatizaci | ## Applied Informatics in Industrial Automation](https://fai.utb.cz/?mdocs-file=33781#page=1)
- [Bachelor s degree programme: Software Engineering | ## Information and comm

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.13s, t_llm=3.43s, t_judge=0.00s_

---

## [160] FAITHFUL — Kým byl Milan Adámek jmenován profesorem?

**Q:** Kým byl Milan Adámek jmenován profesorem?

**A:** **doc. Mgr. Milan Adámek, Ph.D.** byl jmenován profesorem prezidentem republiky **Milošem Zemanem**.

**Zdroje:**
- [Nový rektor Univerzity Tomáše Bati byl slavnostně uveden do funkce](https://fai.utb.cz/aktuality-akce/novy-rektor-univerzity-tomase-bati-byl-slavnostne-uveden-do-funkce/)
- [Prezident Zeman jmenoval dva nové profesory z řad FAI](https://fai.utb.cz/aktuality-akce/prezident-zeman-jmenoval-dva-nove-profesory-z-rad-fai/)
- [pro obor Řízení strojů a procesů | ze dne 11. 5. 2022 | **Pří

**Reason:** Tvrzení, že Milan Adámek byl jmenován profesorem prezidentem Milošem Zemanem, je přímo podloženo kontextem.

_t_search=1.37s, t_llm=5.54s, t_judge=8.14s_

---

## [161] FAITHFUL — Jaký je obor odborného zájmu doc. Ing. Aleše Mizer

**Q:** Jaký je obor odborného zájmu doc. Ing. Aleše Mizery, Ph.D.?

**A:** Odborný zájem **doc. Ing. Aleše Mizery, Ph.D.** zahrnuje:
- **Robotické systémy**
- **Průmysl 4.0**
- **recyklaci polymerů**
- **mechanické testování materiálů**
- **vstřikování termoplastů**
- **teplotní odolnost polymerů**

**Zdroje:**
- [**Studijní program:** Engineering Informatics | **Studijní obor:** Information Technologies | AWOTIMEHIN, O.: Ensemble model pro diagnostiku srdečních chorob. Diplomová práce, Zlín, 2023. Vedoucí d. p](https://fai.utb.cz/?mdocs-file=31072#page=57)
- [**Studij

**Reason:** Všechny uvedené obory odborného zájmu doc. Ing. Aleše Mizery, Ph.D. jsou přímo zmíněny v kontextu na webové stránce FAI UTB ve Zlíně.

_t_search=1.50s, t_llm=8.94s, t_judge=8.41s_

---

## [162] FAITHFUL — Jaký je typ studia pro specializaci Softwarové inž

**Q:** Jaký je typ studia pro specializaci Softwarové inženýrství?

**A:** Pro studijní program **Informační technologie** se specializací **Softwarové inženýrství** existují tyto typy studia:

*   **Magisterské (Mgr.)** – forma **Prezenční**, **Kombinovaná**.
*   **Bakalářské (Bc.)** – forma **Prezenční**.

**Zdroje:**
- [Studijní program: Softwarové inženýrství — Softwarové inženýrství (Mgr.)](https://www.utb.cz/vyhledavac-oboru/informacni-technologie-mgr/softwarove-inzenyrstvi-mgr/)
- [Studijní program: Softwarové inženýrství — Softwarové inženýrství (Mgr.)](https:/

**Reason:** Všechny uvedené typy studia (magisterské a bakalářské) a jejich formy (prezenční, kombinovaná) jsou správně odvozeny z kontextu.

_t_search=1.38s, t_llm=8.05s, t_judge=8.52s_

---

## [163] FAITHFUL — Jaký je název oblasti vědeckého zájmu Ing. Adama V

**Q:** Jaký je název oblasti vědeckého zájmu Ing. Adama Viktora, Ph.D.?

**A:** Odborné zaměření a oblasti vědeckého zájmu **Ing. Adama Viktora, Ph.D.** jsou:

- **Umělá Inteligence**
- **Adaptivní strategie pro algoritmus Diferenciální Evoluce**
- **Datamining**

**Zdroje:**
- [Ing. Adam Viktorin, Ph.D.](https://fai.utb.cz/contacts/ing-adam-viktorin-ph-d/)
- [# 7 Ústavy fakulty Ing. Milan Oulehla, Ph.D.](https://fai.utb.cz/?mdocs-file=33901#page=17)
- [# 7 Ústavy fakulty Ing. Milan Oulehla, Ph.D.](https://fai.utb.cz/?mdocs-file=33977#page=17)
- [**Ing. Adam Viktorin, Ph.D.

**Reason:** Všechny uvedené oblasti vědeckého zájmu (Umělá Inteligence, Adaptivní strategie pro algoritmus Diferenciální Evoluce, Datamining) jsou přímo zmíněny v kontextu.

_t_search=1.40s, t_llm=7.24s, t_judge=8.55s_

---

## [164] PARTIAL — Jaký je název studijního programu, který se vzdělá

**Q:** Jaký je název studijního programu, který se vzdělává na Fakultě aplikované informatiky UTB ve Zlíně?

**A:** V poskytnutém kontextu jsou uvedeny různé studijní programy v závislosti na stupni studia a akademickém roce. Prosím o upřesnění, zda se dotazujete na bakalářské, magisterské nebo doktorské studium.

Zde jsou uvedené programy podle typu studia:

**Doktorské studijní programy (Ph.D.):**
- **Informační technologie**
- **Automatické řízení a informatika**
- **Bezpečné technologie, systémy a management**

**Bakalářské studijní programy:**
- **Aplikovaná informatika v průmyslové automatizaci** (se sp

**Reason:** Odpověď uvádí "doktorské studijní programy (Ph.D.)" s konkrétními názvy, které jsou v kontextu uvedeny, ale v kontextu je jasné, že se jedná o **akreditované programy Ph.D. studia**, nikoli o **bakalářské nebo magisterské**. Odpověď však nesprávně zařazuje bakalářské a magisterské programy do Ph.D. studia, což je nepodložené kontextem.

_t_search=1.49s, t_llm=23.06s, t_judge=12.24s_

---

## [165] FAITHFUL — Jaké jsou hodiny ústní konzultace doc. Ing. Zdenky

**Q:** Jaké jsou hodiny ústní konzultace doc. Ing. Zdenky Prokopové, CSc.?

**A:** Úřední hodiny **doc. Ing. Zdenky Prokopové, CSc.** (v roli proděkanky pro magisterské studium) jsou:

- **Úterý**: **09:00**-**11:00** hod.
- **Středa**: **13:00**-**15:00** hod.
- **Pátek**: **10:00**-**12:00** hod.

**Zdroje:**
- [Proděkan pro magisterské studium](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/akademicti-funkcionari/prodekan-pro-magisterske-studium/)
- [Student Affairs Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/student-affairs-de

**Reason:** Všechny uvedené úřední hodiny doc. Ing. Zdenky Prokopové, CSc. jsou přesně podloženy kontextem z prvního zdroje.

_t_search=1.55s, t_llm=10.45s, t_judge=8.52s_

---

## [166] FAITHFUL — Do kdy je přijímací řízení pro magisterský studijn

**Q:** Do kdy je přijímací řízení pro magisterský studijní program v letním semestru akademického roku 2025/2026?

**A:** Pro akademický rok **2025/2026** jsou v kontextu uvedeny tyto termíny ukončení kol přijímacího řízení do magisterského studia:

- Termín ukončení **1. kola** přijímacího řízení je **31. 7. 2025**.
- Termín ukončení **2. kola** přijímacího řízení je **30. 9. 2025**.

**Zdroje:**
- [Magisterské studium](https://fai.utb.cz/studium/prijimaci-rizeni/magisterske-studium/)
- [FAI vyhlašuje 2. kolo přijímacího řízení do bakalářských a magisterských studijních programů pro rok 2025/26](https://fai.utb.cz

**Reason:** Odpověď správně uvádí termíny ukončení 1. a 2. kola přijímacího řízení, které jsou přímo uvedeny v kontextu.

_t_search=1.42s, t_llm=9.46s, t_judge=6.87s_

---

## [167] UNFAITHFUL — Do kdy je nutné odevzdat diplomovou a bakalářskou 

**Q:** Do kdy je nutné odevzdat diplomovou a bakalářskou práci?

**A:** Termín odevzdání bakalářské a diplomové práce se liší podle akademického roku:

*   **květen-červen 2025**: nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**).
*   **červen 2016**: nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**).
*   **květen-červen 2020**: nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**).
*   **květen-červen 2023**: nejpozději však **14 dní** před termínem státních závěrečných zkoušek (*

**Reason:** Odpověď obsahuje termíny jako "červen 2016" a "červen 2017", které nejsou v kontextu uvedeny a nejsou podloženy žádným zdrojem.

_t_search=1.35s, t_llm=36.18s, t_judge=9.61s_

---

## [168] FAITHFUL — Jak se jmenuje vedoucí výzkumné skupiny A.I.Lab?

**Q:** Jak se jmenuje vedoucí výzkumné skupiny A.I.Lab?

**A:** V kontextu jsou uvedeni vedoucí jednotlivých výzkumných skupin v rámci **A.I.Lab**:

- **Assoc. Prof. Roman Senkerik, Ph.D.** (Head of the **Evolutionary computing research group**)
- **Assoc. Prof. Zuzana Kominkova Oplatkova, Ph.D.** (Head of the **Machine learning research group**)
- **Ing. Michal Pluhacek, Ph.D.** (Head of the **Swarm robotics research group**)

**Zdroje:**
- [Program chair section Simulation of Intelligent Systems konference ECMS 2019 | IPC /TPC member pro konference GECCO, 

**Reason:** Všechny uvedené jména a tituly vedoucích výzkumných skupin v A.I.Lab jsou přesně podloženy kontextem.

_t_search=1.38s, t_llm=10.63s, t_judge=6.74s_

---

## [169] FAITHFUL — Kdo byl jedním z prezentujících expertů z organiza

**Q:** Kdo byl jedním z prezentujících expertů z organizace WHO World Health Organization?

**A:** 

**Zdroje:**
- [Mezinárodní AI Symposium 2025 na UTB](https://fai.utb.cz/aktuality-akce/mezinarodni-ai-symposium-2025-na-utb/)
- [# Konference se koná pod záštitou](https://fai.utb.cz/?mdocs-file=30051#page=2)
- [# The conference is held under the auspices of](https://fai.utb.cz/?mdocs-file=30053#page=2)

**Reason:** Odpověď asistenta neobsahuje žádné tvrzení, protože uživatel ještě nezadl otázku a odpověď asistenta je prázdná.

_t_search=1.61s, t_llm=4.67s, t_judge=7.45s_

---

## [170] FAITHFUL — V jaké době se konala mezinárodní odborná akce AI 

**Q:** V jaké době se konala mezinárodní odborná akce AI Symposium 2025 na UTB?

**A:** Mezinárodní odborná akce **AI Symposium 2025** se konala ve dnech **20-24.10. 2025**.

**Zdroje:**
- [Mezinárodní AI Symposium 2025 na UTB](https://fai.utb.cz/aktuality-akce/mezinarodni-ai-symposium-2025-na-utb/)
- [AI Symposium 2025](https://fai.utb.cz/aktuality-akce/ai-symposium-2025/)
- [Kybernetická bezpečnost 2025](https://fai.utb.cz/aktuality-akce/kyberneticka-bezpecnost-2025/)
- [ve studijních programech uskutečňovaných na FAI. | Připravuje se směrnice upravující Stipendijní řád, směrnice

**Reason:** Tvrzení, že AI Symposium 2025 se konalo ve dnech 20–24.10. 2025, je přímo uvedeno v kontextu.

_t_search=1.45s, t_llm=6.15s, t_judge=8.47s_

---

## [171] FAITHFUL — Kdy začíná Workshop pro končící ročníky?

**Q:** Kdy začíná Workshop pro končící ročníky?

**A:** Workshop pro končící ročníky začíná v **8:15 hod.** (v termínech **18. 9. 2024** nebo **25. 9. 2024**).

**Zdroje:**
- [Workshop pro končící ročníky](https://fai.utb.cz/workshop-koncici/)
- [# Workshop pro studenty končících ročníků FAI](https://fai.utb.cz/?mdocs-file=31932#page=1)
- [bakalářské studijní programy realizované na Fakultě aplikované informatiky pro | akademický rok 2023/2024 . | 6. Projednání návrhu Směrnice k veřejně vyhlášenému přijímacímu řízení pro](https://fai.utb.cz/?mdocs-fi

**Reason:** Všechny uvedené informace o čase začátku Workshoppu (8:15 hod.) a termínech (18. 9. 2024 a 25. 9. 2024) jsou přesně podloženy kontextem.

_t_search=1.25s, t_llm=7.07s, t_judge=9.94s_

---

## [172] UNFAITHFUL — Jak se jmenuje garant Workshopu?

**Q:** Jak se jmenuje garant Workshopu?

**A:** 

**Zdroje:**
- [Příprava BP/DP pro odevzdání](https://fai.utb.cz/student/statni-zaverecne-zkousky/bakalarske-a-diplomove-prace-bp-dp/priprava-bp/dp-pro-odevzdani/)
- [Program/Specializace Garant Sekretariát | **Irena Vopatřilová** | (U51/714)](https://fai.utb.cz/?mdocs-file=31932#page=11)

**Reason:** Odpověď asistenta neobsahuje žádnou informaci o jméně garanta Workshopu, protože kontext neuvádí jméno garanta Workshopu, ale pouze jméno Irena Vopatřilová jako garanta programu/Specializace.

_t_search=1.14s, t_llm=3.35s, t_judge=9.03s_

---

## [173] FAITHFUL — Která firma má v portfoliu značku ETA?

**Q:** Která firma má v portfoliu značku ETA?

**A:** Značku **ETA** má v portfoliu skupina **HP TRONIC**.

**Zdroje:**
- [Workshop pro končící ročníky](https://fai.utb.cz/workshop-koncici/)
- [ELEKTRO-LUMEN, s.r.o.](https://fai.utb.cz/?mdocs-file=1663#page=119)
- [Institut pro testování a certifikaci, a.s. WISTA s.r.o.](https://fai.utb.cz/?mdocs-file=27627#page=170)
- [CONTINENTAL MATADOR RUBBER, s.r.o.](https://fai.utb.cz/?mdocs-file=1661#page=119)
- [Ing. Dana Hanusová](https://fai.utb.cz/?mdocs-file=20772#page=173)

**Reason:** Tvrzení, že značku ETA má v portfoliu skupina HP TRONIC, je přímo podloženo kontextem.

_t_search=1.47s, t_llm=5.07s, t_judge=7.84s_

---

## [174] FAITHFUL — Jaký je počet přijímaných studentů do oboru Inform

**Q:** Jaký je počet přijímaných studentů do oboru Informační technologie v akademickém roce 2026/2027?

**A:** Pro akademický rok **2026/2027** jsou v **1. kole přijímacího řízení** plánovány tyto počty přijímaných studentů do studijního programu **Informační technologie** (forma studia **prezenční**):

- **60** studentů

**Zdroje:**
- [Doktorské studium](https://fai.utb.cz/studium/prijimaci-rizeni/doktorske-studium/)
- [každý studijní program. | (5) Termín ukončení 1. kola přijímacího řízení do magisterského studijního programu je 31. 7. 2025, | pro 2. kolo přijímacího řízení je to 30. 9. 2025.](https:/

**Reason:** Číslo 60 studentů pro studijní program Informační technologie v prezenční formě studia pro akademický rok 2026/2027 je přímo uvedeno v kontextu.

_t_search=1.34s, t_llm=7.77s, t_judge=8.51s_

---

## [175] FAITHFUL — Do kdy probíhá zkouškové období 2. ročníku magiste

**Q:** Do kdy probíhá zkouškové období 2. ročníku magisterského studia v letním semestru akademického roku 2019/2020?

**A:** Zkouškové období 2. ročníku magisterského studia v letním semestru akademického roku 2019/2020 probíhá v termínu od **4. 5. 2020** do **23. 5. 2020**.

**Zdroje:**
- [Ukončení bakalářského studijního programu v ak. roce 2019/20, přijímání do | navazujícího magisterského studijního programu a RD/19/20 Ukončení navazujícího | magisterského stupně studia v ak. roce 20](https://fai.utb.cz/?mdocs-file=17596#page=1)
- [daný studijní obor. | Státní závěrečné zkoušky proběhnou v období od pondělí 24. 8.

**Reason:** Tvrzení odpovědi, že zkouškové období 2. ročníku magisterského studia probíhá od 4. 5. 2020 do 23. 5. 2020, je přímo podloženo kontextem.

_t_search=1.35s, t_llm=8.14s, t_judge=10.15s_

---

## [176] PARTIAL — Jaký předmět vede Martin Pospíšilík v zimním semes

**Q:** Jaký předmět vede Martin Pospíšilík v zimním semestru roku 2023/2024?

**A:** V zimním semestru akademického roku **2023/2024** vede **Martin Pospíšilík** následující předměty:

*   **AP3EJ**: **Elektromagnetické jevy v informatice** (program **Softwarové inženýrství**)
*   **AP9EK**: **Elektromagnetická kompatibilita** (program **Bezpečnostní technologie, systémy a management**)
*   **AP9NE**: **Návrh elektronických obvodů** (program **Bezpečnostní technologie, systémy a management**)
*   **AP8EK**: **Elektromagnetická kompatibilita** (program **Automatické řízení a info

**Reason:** Odpověď obsahuje nepodložený předmět **AP8EK: Elektromagnetická kompatibilita** v programu **Automatické řízení a informatika v průmyslu 4.0**, který je uveden v kontextu pouze pro akademický rok **2023/2024** v kombinované formě studia, ale v odpovědi není uvedena forma studia.

_t_search=1.41s, t_llm=13.91s, t_judge=9.76s_

---

## [177] UNFAITHFUL — Kolik kreditů má předmět AE3EJ?

**Q:** Kolik kreditů má předmět AE3EJ?

**A:** Pro předmět **AE3EJ** (**Elektromagnetické jevy v informatice**) jsou v kontextu uvedeny následující hodnoty kreditů:

*   V akademickém roku **2018/2019** (studijní program **Inženýrská informatika**, **2.ročník**, obor **Softwarové inženýrství**): **5** kreditů.
*   V akademickém roku **2019/2020** (studijní program **Inženýrská informatika**, **2.ročník**, obor **Softwarové inženýrství**): **5** kreditů.
*   V akademickém roku **2020/2021**: **3** kredity.

**Zdroje:**
- [**Studijní program: 

**Reason:** Odpověď uvádí, že v akademickém roce 2020/2021 má předmět AE3EJ **3 kredity**, ale tento údaj není v kontextu podložen — v kontextu pro rok 2020/2021 není uveden počet kreditů pro AE3EJ, ale jen hodnocení předmětu (4,33).

_t_search=1.18s, t_llm=15.14s, t_judge=11.89s_

---

## [178] FAITHFUL — Do kdy probíhá předzápis na sportovní aktivity v l

**Q:** Do kdy probíhá předzápis na sportovní aktivity v letním semestru akademického roku 2021/2022?

**A:** Předzápis na sportovní aktivity pro letní semestr akademického roku **2021/2022** probíhá v období:

- **21. 1. 2022 7:00** – **23. 1. 2022 23:59** hodin (dle dokumentu *Předzápis na sportovní aktivity pro LS akademický rok 2021/2022 (21.1.2022 - 23.1.2022)*)
- **21. 1. 2022** – **23. 1. 2022** (dle dokumentu *LETNÍ SEMESTR*)
- **od 21. 1. 2022 7:00 hod** do **23. 1. 2022 24:00 hod** (dle dokumentu *Vnitřní normy Univerzity Tomáše Bati ve Zlíně*)

**Zdroje:**
- [Předzápis na sportovní aktivity p

**Reason:** Všechny uvedené termíny pro předzápis na sportovní aktivity v letním semestru akademického roku 2021/2022 jsou správně a podloženě v kontextu.

_t_search=1.36s, t_llm=19.69s, t_judge=10.29s_

---

## [179] FAITHFUL — Kdo mám kontaktovat v případě nejasností o přijíma

**Q:** Kdo mám kontaktovat v případě nejasností o přijímacím řízení?

**A:** Kontakt závisí na typu studijního programu, o který máte zájem:

*   **Bakalářské studium**:
    *   E-mail: **studium@fai.utb.cz**
    *   Telefon: **576 035 052**
*   **Individuální přijímací řízení**:
    *   E-mail: **studium@fai.utb.cz**
    *   Telefon: **576 035 051**
*   **Doktorské studium**:
    *   E-mail: **studium-phd@fai.utb.cz**
*   **Magisterské studium**:
    *   E-mail: **studium@fai.utb.cz**
    *   Telefon: **576 035 051**
*   **Přijímací řízení do doktorského studia (dle dok

**Reason:** Všechny uvedené kontaktní údaje jsou správně odvozeny z kontextu a odpovídají informacím z webových stránek a dokumentů.

_t_search=1.38s, t_llm=21.52s, t_judge=9.09s_

---

## [180] FAITHFUL — Jaký je název formuláře pro žádost o stipendium?

**Q:** Jaký je název formuláře pro žádost o stipendium?

**A:** Název formuláře závisí na typu stipendia, o které žádáte:

*   **Mimořádné stipendium**:
    *   **Žádost o mimořádné stipendium** (podává student).
    *   **Návrh na přiznání mimořádného stipendia** (podávají všichni mimo studenta).
*   **Sociální stipendium**:
    *   **Formulář žádosti o přiznání sociálního stipendia**.
*   **Ubytovací stipendium**:
    *   **Žádost o přiznání ubytovacího stipendia** (podává se elektronicky v **IS/STAG**).
*   **Doktorské stipendium**:
    *   **Žádost o akt

**Reason:** Všechny uvedené názvy formulářů pro jednotlivá stipendia jsou přímo zmíněny v kontextu.

_t_search=1.33s, t_llm=14.97s, t_judge=7.69s_

---

## [181] FAITHFUL — Jaké je telefonní číslo Vice-Dekana pro spolupráci

**Q:** Jaké je telefonní číslo Vice-Dekana pro spolupráci s průmyslem?

**A:** Telefonní číslo pro **prof. Ing. Vladimír Vašek, CSc.**, proděkana pro spolupráci s průmyslem, je **+420 576 035 254**.

**Zdroje:**
- [Contact](https://fai.utb.cz/en/cooperation/contact/)
- [Contact Us](https://fai.utb.cz/en/contact-us/)
- [Vice-Dean for Cooperation with Industry](https://fai.utb.cz/en/faculty/about-us/structure/academic-functionaries/vice-dean-for-cooperation-with-industry/)
- [Cooperation with Industry Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workp

**Reason:** Telefonní číslo +420 576 035 254 pro prof. Ing. Vladimír Vašek, CSc., proděkana pro spolupráci s průmyslem, je několikrát uvedeno v kontextu.

_t_search=1.39s, t_llm=6.31s, t_judge=8.19s_

---

## [182] FAITHFUL — Úřední hodiny jsou zrušeny od kterého dne?

**Q:** Úřední hodiny jsou zrušeny od kterého dne?

**A:** Úřední hodiny Studijního oddělení jsou zrušeny od středy **10.3.2021** do odvolání.

**Zdroje:**
- [Zrušení úředních hodin studijního oddělení - od 10. března 2021](https://fai.utb.cz/uncategorized/zmena-urednich-hodin-studijniho-oddeleni-od-14-rijna-2020/)
- [Změna úředních hodin studijního oddělení a provoz Areálové studovny v letních měsících](https://fai.utb.cz/aktuality-akce/zmena-urednich-hodin-studijniho-oddeleni-v-letnich-mesicich/)
- [Plánovaná odstávka elektrické energie 14. a 21.5.201

**Reason:** Tvrzení, že úřední hodiny Studijního oddělení jsou zrušeny od středy 10.3.2021 do odvolání, je přímo uvedeno v kontextu.

_t_search=1.30s, t_llm=5.83s, t_judge=8.44s_

---

## [183] FAITHFUL — Na kterého oboru byl prof. Mgr. Milan Adámek, PhD.

**Q:** Na kterého oboru byl prof. Mgr. Milan Adámek, PhD. jmenován?

**A:** prof. Mgr. **Milan Adámek, PhD.** byl jmenován profesorem v oboru **Řízení strojů a procesů**.

**Zdroje:**
- [Nový rektor Univerzity Tomáše Bati byl slavnostně uveden do funkce](https://fai.utb.cz/aktuality-akce/novy-rektor-univerzity-tomase-bati-byl-slavnostne-uveden-do-funkce/)
- [pro obor Řízení strojů a procesů | ze dne 11. 5. 2022 | **Přítomni:** členové Vědecké rady FAI (viz příloha č. 1 Zápisu ze zasedání Vědecké rady](https://fai.utb.cz/?mdocs-file=24019#page=1)
- [(viz níže) o schválen

**Reason:** Tvrzení, že prof. Mgr. Milan Adámek, PhD. byl jmenován profesorem v oboru Řízení strojů a procesů, je přímo podloženo kontextem.

_t_search=1.51s, t_llm=5.54s, t_judge=8.73s_

---

## [184] FAITHFUL — Kdo vede výzkumný projekt Machine Learning in Cybe

**Q:** Kdo vede výzkumný projekt Machine Learning in Cyber Security?

**A:** Výzkumný projekt **MACHINE LEARNING IN CYBER SECURITY** vede:

*   **Assoc. Prof. Ing. Zuzana Komínková Oplatková, Ph.D.** (v některých částech kontextu uvedena jako **Supervisor** nebo **Supervisor: Assoc. Prof. Ing. Komínková Oplatková Zuzana, Ph.D.**).

**Zdroje:**
- [Thesis Topics](https://fai.utb.cz/en/faculty/about-us/structure/faculty-centres-and-other-web-pages/ailab/thesis-topics/)
- [**Programme:** **IT-EN** | ***Abstract:*** | Cyber security is a very spoken word currently. The curren

**Reason:** Odpověď správně uvádí, že výzkumný projekt "Machine Learning in Cyber Security" vede Assoc. Prof. Ing. Zuzana Komínková Oplatková, Ph.D., což je informace přímo uvedená v kontextu.

_t_search=1.32s, t_llm=8.38s, t_judge=6.99s_

---

## [185] FAITHFUL — Kterou fakultu navštěvuje student programu Bezpečn

**Q:** Kterou fakultu navštěvuje student programu Bezpečnostní technologie, systémy a management — Specializace: Bezpečnostní technologie (Mgr.)?

**A:** Student programu **Bezpečnostní technologie, systémy a management — Specializace: Bezpečnostní technologie (Mgr.)** navštěvuje **Fakultu aplikované informatiky (FAI), Univerzitu Tomáše Bati ve Zlíně**.

**Zdroje:**
- [Studijní program: Bezpečnostní technologie — Bezpečnostní technologie (Mgr.)](https://www.utb.cz/vyhledavac-oboru/bezpecnostni-technologie-systemy-a-management-mgr/bezpecnostni-technologie-mgr/)
- [Studijní program: Bezpečnostní management — Bezpečnostní management (Mgr.)](https://

**Reason:** Tvrzení, že student navštěvuje Fakultu aplikované informatiky (FAI), Univerzitu Tomáše Bati ve Zlíně, je přímo uvedeno v kontextu.

_t_search=1.15s, t_llm=6.82s, t_judge=7.25s_

---

## [186] FAITHFUL — Kdo je vedoucím cvičení ke kurzu Základy účetnictv

**Q:** Kdo je vedoucím cvičení ke kurzu Základy účetnictví (A4UCT)?

**A:** Vedoucím cvičení ke kurzu **Základy účetnictí (A4UCT)** je **Ing. Michal Pleva**.

**Zdroje:**
- [Ing. Michal Pleva](https://fai.utb.cz/contacts/ing-michal-pleva/)
- [AP4WT Webové technologie Ing. Petr Navrátil, Ph.D. Semináře jsou bohužel naprosto zbytečné, chápu že Děkuji za Vaše připomínky. Je mi líto, že Vám semináře](https://fai.utb.cz/?mdocs-file=28646#page=24)
- [PŘEHLED SCHVÁLENÝCH TÉMAT PRACÍ PRO STUDIJNÍ PROGRAM Bc-ITA - ak. rok 2022/23 | **Vedoucí práce Název práce Anotace práce Rezer

**Reason:** Tvrzení, že vedoucím cvičení ke kurzu Základy účetnictví (A4UCT) je Ing. Michal Pleva, je přímo podloženo informací z kontextu.

_t_search=1.40s, t_llm=5.26s, t_judge=8.56s_

---

## [187] FAITHFUL — Do kdy se končil projekt Rozvoj personálního zabez

**Q:** Do kdy se končil projekt Rozvoj personálního zabezpečení vědecko-výzkumných činností Univerzity Tomáše Bati ve Zlíně?

**A:** Projekt **Rozvoj personálního zabezpečení vědecko-výzkumných činností Univerzity Tomáše Bati ve Zlíně** (projekt č. **CZ.1.07/2.3.00/30.0035**) trval v letech **2013**–**2015**.

**Zdroje:**
- [*P***ŘÍLOHA** *G*](https://fai.utb.cz/?mdocs-file=15721#page=9)
- [## Příjmení a jméno Datum](https://fai.utb.cz/?mdocs-file=15729#page=13)
- [[O6] LIPIDIESEL - Adding value to lipid waste streams through a new production](https://fai.utb.cz/?mdocs-file=15709#page=51)
- [Ing. Michal Pleva](https://fai.utb

**Reason:** Tvrzení, že projekt trval v letech 2013–2015, je přímo podloženo kontextem, který uvádí stejná data ve více než jednom místě.

_t_search=1.37s, t_llm=9.00s, t_judge=9.41s_

---

## [188] UNFAITHFUL — Kdo je přednášející ke kurzu Podnikové informační 

**Q:** Kdo je přednášející ke kurzu Podnikové informační systémy (A3PIS)?

**A:** Přednášejícím ke kurzu **Podnikové informační systémy** (**A3PIS**) je **Ing. Michal Pleva**.

**Zdroje:**
- [Ing. Michal Pleva](https://fai.utb.cz/contacts/ing-michal-pleva/)
- [Studijní program: Inženýrská informatika | 2.ročník | Studijní obor: Informační technologie v administrativě](https://fai.utb.cz/?mdocs-file=10550#page=2)
- [**Studijní program: Inženýrská informatika** | **2.ročník** | **Studijní obor: Informační technologie v administrativě**](https://fai.utb.cz/?mdocs-file=10578#page

**Reason:** Kontext jasně uvádí, že přednášejícím ke kurzu **A3PIS** je **Ing. Jan Valouch, Ph.D.**, nikoli **Ing. Michal Pleva**.

_t_search=1.35s, t_llm=5.33s, t_judge=8.26s_

---

## [189] FAITHFUL — Jaký je maximální počet bodů v předmětu Softwarové

**Q:** Jaký je maximální počet bodů v předmětu Softwarové inženýrství?

**A:** Na tuto otázku nemám v databázi dostatek informací.

**Zdroje:**
- [všech ústavů s výjimkou ÚM vypsali alespoň 2 BP pro studijní program Softwarové inženýrství a | 1 DP pro studijní program Informační technologie. | (3) Za vypsání dostatečného počtu témat jednotlivých](https://fai.utb.cz/?mdocs-file=31844#page=2)
- [*Internal Norms and Regulations, Faculty of Applied Informatics, Tomas Bata University in Zlín*](https://fai.utb.cz/?mdocs-file=26704#page=9)
- [Studijní program: **[DŮLEŽITÉ] Softwa

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.57s, t_llm=4.23s, t_judge=0.00s_

---

## [190] UNFAITHFUL — Jaké je aktuální číslo uživatelů v Moodle?

**Q:** Jaké je aktuální číslo uživatelů v Moodle?

**A:** Současným, často používaným systémem e-learningu je např. Moodle s **68,7 miliony** uživateli.

**Zdroje:**
- [materiálů, či metodické podpory pro učitele. Proto se implementace nového RVP posunula a je](https://fai.utb.cz/?mdocs-file=33623#page=328)
- [*Vnitřní normy Fakulty aplikované informatiky, Univerzity Tomáše Bati ve Zlíně*](https://fai.utb.cz/?mdocs-file=18549#page=1)
- [předmětů realizovaných hlavně ve studijních programech Softwarové inženýrství | a Informační technologie. V případě, 

**Reason:** Číslo 68,7 miliony uživatelů v Moodle je v kontextu uvedeno v roce 2016 (Schuster, Groß, Vossen, Richert, Jeschke, 2016), ale v odpovědi není zmíněn rok, kdy bylo toto číslo zaznamenáno, což může vést k nesprávné interpretaci aktuálního stavu. Navíc dotaz byl zaměřen na "aktuální číslo uživatelů", zatímco kontext uvádí data z roku 2016, což není aktuální.

_t_search=1.48s, t_llm=5.23s, t_judge=12.55s_

---

## [191] FAITHFUL — Kolik zemí používá platformu Moodle?

**Q:** Kolik zemí používá platformu Moodle?

**A:** Platformu Moodle používá **226** zemí.

**Zdroje:**
- [materiálů, či metodické podpory pro učitele. Proto se implementace nového RVP posunula a je](https://fai.utb.cz/?mdocs-file=33623#page=328)
- [Matematika, Programování, teoretické předměty apod. | **Simulátor volebních modelů** Cílem práce je implementace většího počtu existujících volebních modelů (poměrových i většinových) | nejen v ČR, al](https://fai.utb.cz/?mdocs-file=19126#page=1)
- [*Strana* 3 *(celkem* 5*) Zapis20-06-184*](https://fa

**Reason:** Číslo 226 zemí, které používají platformu Moodle, je přímo uvedeno v kontextu.

_t_search=1.22s, t_llm=4.17s, t_judge=7.17s_

---

## [192] FAITHFUL — Jaký je název akce konané na UTB ve spolupráci s j

**Q:** Jaký je název akce konané na UTB ve spolupráci s jinou institucí od 8.-14. května?

**A:** V poskytnutém kontextu není uvedena akce konaná na UTB ve spolupráci s jinou institucí v termínu **8.–14. 5.** (v kontextu se objevuje pouze sekce s tímto časovým údajem, ale neuvádí konkrétní název akce pro tento přesný rozsah).

**Zdroje:**
- [## POSLECHNI SI - NEJNOVĚJŠÍ PODCASTY UTB](https://www.utb.cz/?mdocs-file=65168#page=12)
- [od 3. do 10. května 2023 a vedle Konference chystá i bohatý kulturní program. | **Kdy?** 9. května 2023 | **Kde?** Impact Hub, třída Tomáše Bati 829, Zlín](https:

**Reason:** Odpověď správně uvádí, že v kontextu není uvedena konkrétní akce konaná na UTB ve spolupráci s jinou institucí v termínu 8.–14. 5., což odpovídá informacím z kontextu.

_t_search=1.39s, t_llm=8.71s, t_judge=9.93s_

---

## [193] FAITHFUL — Jaký je počet studentů programu N0613A140022 k 31.

**Q:** Jaký je počet studentů programu N0613A140022 k 31. 10. 2023?

**A:** V kontextu pro program **N0613A140022 - Informační technologie** jsou k **31. 10. 2023** uvedeny tyto údaje o počtu zahraničních studentů (vč. studentů ze Slovenska):

- **N0613A140022 - Informační technologie**: **222** (celkem)

**Zdroje:**
- [N0613A140023 - Information Technologies 0 29 0 29](https://fai.utb.cz/?mdocs-file=31072#page=26)
- [N0613A140022 - Informační technologie 0 222 0 222](https://fai.utb.cz/?mdocs-file=30704#page=26)
- [**Akreditované studijní programy** B0613A140020-Softwa

**Reason:** Odpověď správně uvádí, že počet studentů programu N0613A140022 k 31. 10. 2023 je 222, což je údaj přímo uvedený v kontextu.

_t_search=1.36s, t_llm=9.02s, t_judge=7.66s_

---

## [194] FAITHFUL — Jaké je telefonní číslo ředitele CEBIA-Tech Region

**Q:** Jaké je telefonní číslo ředitele CEBIA-Tech Regionálního výzkumného centra?

**A:** Telefonní číslo ředitele regionálního výzkumného centra **CEBIA-Tech** **prof. Ing. Vladimír Vašek, CSc.** je **+420 576 035 254**.

**Zdroje:**
- [Kontakt](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/regionalni-vyzkumne-centrum-cebia-tech/kontakt/)
- [Realizační tým](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/regionalni-vyzkumne-centrum-cebia-tech/zamestnanci/realizacni-tym/)
- [Nabídka odborné spolupráce](https://fai.utb.cz/o-fakulte/zakladni-informac

**Reason:** Telefonní číslo +420 576 035 254 pro ředitele CEBIA-Tech prof. Ing. Vladimíra Vaška, CSc. je správně uvedeno v kontextu.

_t_search=1.26s, t_llm=7.09s, t_judge=9.18s_

---

## [195] FAITHFUL — Které místo má adresu nám. T.G.Masaryka 5555?

**Q:** Které místo má adresu nám. T.G.Masaryka 5555?

**A:** Na adrese **nám. T. G. Masaryka 5555** se nacházejí:

- **Univerzita Tomáše Bati ve Zlíně** (včetně fakturačních údajů)
- **Univerzitní centrum UTB** (budova **U13**)
- **Knihovna** (v rámci seznamu míst na adrese **nám. T. G. Masaryka 5555, 760 01 Zlín**)

**Zdroje:**
- [## Požadavky na nákup s celkovou sumou do](https://fai.utb.cz/?mdocs-file=10025#page=5)
- [## Požadavky na nákup s celkovou sumou do](https://fai.utb.cz/?mdocs-file=2233#page=5)
- [# SPRÁVNÉ FAKTURAČNÍ ÚDAJE UTB:](https://fai.u

**Reason:** Všechny uvedené místa (Univerzita Tomáše Bati ve Zlíně, Univerzitní centrum UTB, Knihovna) jsou podloženy kontextem, který uvádí adresu nám. T. G. Masaryka 5555 pro tyto objekty.

_t_search=1.27s, t_llm=11.09s, t_judge=9.95s_

---

## [196] FAITHFUL — Jaký je nový časový úsek pro předmět Identifikace 

**Q:** Jaký je nový časový úsek pro předmět Identifikace systémů?

**A:** Pro předmět **Identifikace systémů** (stupeň studia **Mgr.**) jsou v kontextu uvedeny tyto období realizace výuky:
- **1996 2001**
- **2004-2005**
- **2022**
- **2022-2023**

**Zdroje:**
- [3 Programová podpora automatického řízení Bc. 2002-2010 | 4 Základy automatizace Bc. 1993-1994, 1997-2001 | 5 Identifikace systémů Mgr. 1996 2001, 2004-2005, (bakalářský)](https://fai.utb.cz/?mdocs-file=27463#page=1)
- [studijního plánu Softwarového inženýrství Předmět studijního programu na základě zkušenost

**Reason:** Všechny uvedené období realizace výuky pro předmět "Identifikace systémů" (1996 2001, 2004-2005, 2022, 2022-2023) jsou přímo uvedena v kontextu.

_t_search=1.42s, t_llm=8.49s, t_judge=9.52s_

---

## [197] PARTIAL — Kdo je odborným asistentem v týmu Research Team 2.

**Q:** Kdo je odborným asistentem v týmu Research Team 2. Security Research?

**A:** V týmu **Research Team 2. Security Research** jsou odbornými asistenty:

- **Ing. Jiří Ševčík, PhD.**
- **Ing. Peter Janků, Ph.D.**
- **Ing. Jan Valouch, Ph.D.**
- **Ing. Tomáš Dulík, Ph.D.** (označen jako odborný asistent i junior researcher)
- **Ing. Tomáš Martínek, Ph.D.**
- **Ing. David Šaur, Ph.D.**
- **Ing. Lukáš Králík, Ph.D.**
- **Ing. Stanislav Goňa, Ph.D.**
- **Ing. Stanislav Kovář, Ph.D.**

**Zdroje:**
- [Research Team 2. "Security Research"](https://fai.utb.cz/en/faculty/about-us/str

**Reason:** Odpověď uvádí, že **Ing. Tomáš Dulík, Ph.D.** je označen jako odborný asistent i junior researcher, což není v kontextu uvedeno — v kontextu je pouze uvedeno, že je odborným asistentem, ale ne že je označen jako junior researcher.

_t_search=1.32s, t_llm=13.59s, t_judge=9.12s_

---

## [198] FAITHFUL — Jazyk výuky pro specializaci Průmyslová automatiza

**Q:** Jazyk výuky pro specializaci Průmyslová automatizace je?

**A:** Jazyk výuky pro studijní program **Aplikovaná informatika v průmyslové automatizaci** — **Průmyslová automatizace (Bc.)** je **Čeština**.

**Zdroje:**
- [Studijní program: Průmyslová automatizace — Průmyslová automatizace (Bc.)](https://www.utb.cz/vyhledavac-oboru/aplikovana-informatika-v-prumyslove-automatizaci-bc/prumyslova-automatizace-bc/)
- [**Studijní program: Aplikovaná informatika v průmyslové automatizaci** | **1.ročník** | **Specializace: Průmyslová automatizace**](https://fai.utb.cz/?

**Reason:** Tvrzení, že jazyk výuky je čeština, je přímo uvedeno v kontextu.

_t_search=1.30s, t_llm=6.40s, t_judge=7.53s_

---

## [199] FAITHFUL — Kde lze získat více informací o studijním programu

**Q:** Kde lze získat více informací o studijním programu Aplikovaná informatika v průmyslové automatizaci — Specializace: Průmyslová automatizace (Bc.)?

**A:** Více informací o studijním programu **Aplikovaná informatika v průmyslové automatizaci — Specializace: Průmyslová automatizace (Bc.)** lze získat na následujících místech:

- Webová stránka programu: **https://www.utb.cz/vyhledavac-oboru/aplikovana-informatika-v-prumyslove-automatizaci-bc/prumyslova-automatizace-bc/**
- Obecná stránka přijímacího řízení (pro podmínky přijetí, požadavky, termíny, poplatky a postup podání e-přihlášky): **https://fai.utb.cz/studium/prijimaci-rizeni/bakalarske-studi

**Reason:** Odpověď asistenta uvádí odkazy, které jsou přímo uvedeny v kontextu, a tedy jsou plně podložené.

_t_search=1.16s, t_llm=14.70s, t_judge=7.70s_

---

## [200] FAITHFUL — Kdo vede Vědeckou radu edice Inženýrská informatik

**Q:** Kdo vede Vědeckou radu edice Inženýrská informatika?

**A:** Předsedou Vědecké rady edice **Inženýrská informatika** je **doc. Ing. Bronislav Chramcov, Ph.D.**

**Zdroje:**
- [Složení Vědecké rady edice 'Inženýrská informatika'](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ostatni-organy-fakulty/vedecka-rada-edice-inzenyrska-informatika/slozeni-vedecke-rady-edice-inzenyrska-informatika/)
- [Člen oborové rady studijního programu Inženýrská informatika na FAI UTB ve Zlíně | Předseda fakultní hodnotící komise Interní grantové agentury na FAI UTB

**Reason:** Tvrzení, že předsedou Vědecké rady edice Inženýrská informatika je doc. Ing. Bronislav Chramcov, Ph.D., je přímo podloženo kontextem.

_t_search=1.23s, t_llm=6.02s, t_judge=8.91s_

---

## [201] UNFAITHFUL — Kdo je garantem studijního oboru Integrované systé

**Q:** Kdo je garantem studijního oboru Integrované systémy v budovách - FAI?

**A:** Garantem studijního oboru **Integrované systémy v budovách - FAI** je **Ing. Martin Zálešák, CSc.**

**Zdroje:**
- [Supervisors](https://fai.utb.cz/en/research-and-development/ph-d-studies/supervisors/)
- [Ing. Martin Zálešák, CSc.](https://fai.utb.cz/contacts/ing-martin-zalesak-csc/)
- [Školitelé a konzultanti](https://fai.utb.cz/veda-a-vyzkum/ph-d-studium/skolitele-a-konzultanti/)
- [**Garant studijního programu** | ## Informační technologie v administrativě (ITA) | ## doc. Ing. Petr Šilhavý, 

**Reason:** Kontext uvádí, že garantem studijního oboru Integrované systémy v budovách - FAI je **prof. Mgr. Milan Adámek, Ph.D.**, nikoli Ing. Martin Zálešák, CSc.

_t_search=1.36s, t_llm=5.71s, t_judge=8.67s_

---

## [202] FAITHFUL — Číslo energetického specialisty Ing. Martina Záleš

**Q:** Číslo energetického specialisty Ing. Martina Zálešáka?

**A:** Energetický specialista **Ing. Martin Zálešák, CSc.** má číslo **0001**.

**Zdroje:**
- [Ing. Martin Zálešák, CSc.](https://fai.utb.cz/contacts/ing-martin-zalesak-csc/)
- [člen Oborové rady pro doktorské studium na FS ČVUT v Praze ve studijním oboru 2301V024 Technika | prostředí | člen zkušební komise pro státní doktorské zkoušky a komise pro obhajoby disertačních prací](https://fai.utb.cz/?mdocs-file=12025#page=53)
- [# Příloha č.1: Rozpočet schválených projektů FAI a CebiaTech v rámci students

**Reason:** Číslo energetického specialisty **0001** je uvedeno v kontextu u Ing. Martina Zálešáka.

_t_search=1.46s, t_llm=4.77s, t_judge=6.95s_

---

## [203] FAITHFUL — Jaké jsou předměty, které vede Mgr. Vladimír Poláš

**Q:** Jaké jsou předměty, které vede Mgr. Vladimír Polášek, Ph.D.?

**A:** Na FAI existuje více studijních programů. Upřesněte prosím, který program máte na mysli:
- Aplikovaná informatika v průmyslové automatizaci — Inteligentní systémy s roboty
- Aplikovaná informatika v průmyslové automatizaci — Průmyslová automatizace
- Automatické řízení a informatika
- Automatické řízení a informatika v průmyslu 4.0
- Bezpečnostní technologie, systémy a management
- Bezpečnostní technologie, systémy a management — Bezpečnostní management
- Bezpečnostní technologie, systémy a mana

**Reason:** Odmítnutí/upřesnění — automaticky faithful

_t_search=1.46s, t_llm=0.03s, t_judge=0.00s_

---

## [204] FAITHFUL — Jak dlouho je členství v Klubu absolventů UTB ZDAR

**Q:** Jak dlouho je členství v Klubu absolventů UTB ZDARMA?

**A:** Členství v Klubu absolventů je **ZDARMA** a je otevřené pro všechny absolventy bakalářských, magisterských a doktorských studijních programů na UTB.

**Zdroje:**
- [Klub absolventů](https://fai.utb.cz/absolvent/klub-absolventu/)
- [Benefity](https://fai.utb.cz/absolvent/benefity/)
- [magisterských a 3 doktorských studijních programech. | Co vše FAI za 15 let zažila? | Čtěte tady!](https://www.utb.cz/?mdocs-file=49285#page=1)
- [která se týká oboru, v němž | pracujete? Nabídnout šikovným | studen

**Reason:** Tvrzení, že členství v Klubu absolventů je ZDARMA, je přímo uvedeno v kontextu.

_t_search=1.37s, t_llm=6.28s, t_judge=7.70s_

---

## [205] FAITHFUL — Kolik stojí manipulační poplatek za plastovou kart

**Q:** Kolik stojí manipulační poplatek za plastovou kartu absolventa?

**A:** Manipulační poplatek za zhotovení plastové karty absolventa prostřednictvím Knihovny UTB činí **200,-Kč**.

**Zdroje:**
- [Benefity](https://fai.utb.cz/absolvent/benefity/)
- [# STUDENTSKÁ KARTA](https://fai.utb.cz/?mdocs-file=17896#page=9)
- [# STUDENTSKÁ KARTA](https://fai.utb.cz/?mdocs-file=20728#page=9)
- [*Vnitřní normy Univerzity Tomáše Bati ve Zlíně*](https://fai.utb.cz/?mdocs-file=29078#page=2)
- [***STUDENTSKÁ KARTA***](https://fai.utb.cz/?mdocs-file=11230#page=8)

**Reason:** Tvrzení o manipulačním poplatku 200,- Kč za plastovou kartu absolventa je přímo uvedeno v kontextu.

_t_search=1.27s, t_llm=5.52s, t_judge=7.13s_

---

## [206] FAITHFUL — Kolik slevy mám na představení a koncerty v Národn

**Q:** Kolik slevy mám na představení a koncerty v Národním divadle?

**A:** Absolvent, který se zaregistruje do Klubu absolventů UTB, získá **15 %** slevu na představení a koncerty v **Národním divadle**.

**Zdroje:**
- [Benefity](https://fai.utb.cz/absolvent/benefity/)
- [Studenti UTB do divadla výhodněji!](https://fai.utb.cz/aktuality-akce/studenti-utb-do-divadla-vyhodneji/)
- [3.2 Jednotlivé judikáty](https://fai.utb.cz/?mdocs-file=22145#page=39)
- [programů, který povede k získávání znalostí | **VÍCE INFO** a dovedností, na nichž se jako na podstatných | shodnou prá

**Reason:** Tvrzení o 15 % slevě na představení a koncerty v Národním divadle je přímo uvedeno v kontextu.

_t_search=1.41s, t_llm=6.30s, t_judge=7.65s_

---

## [207] FAITHFUL — Jak se jmenuje technický inženýr v sekci External 

**Q:** Jak se jmenuje technický inženýr v sekci External members?

**A:** V sekci **External members** (v rámci **ailab**) je uveden technický inženýr:

- **Ing. Peter Janku Ph.D.**

**Zdroje:**
- [Our Team](https://fai.utb.cz/en/faculty/about-us/structure/faculty-centres-and-other-web-pages/ailab/our-team/)
- [prof. RNDr. Vladimír Aubrecht, CSc.](https://fai.utb.cz/?mdocs-file=17849#page=15)
- [prof. RNDr. Vladimír Aubrecht, CSc.](https://fai.utb.cz/?mdocs-file=14007#page=16)
- [prof. RNDr. Vladimír Aubrecht, CSc.](https://fai.utb.cz/?mdocs-file=31072#page=15)
- [pro

**Reason:** Tvrzení, že v sekci **External members** je uveden technický inženýr **Ing. Peter Janku Ph.D.**, je podloženo kontextem, který uvádí jeho údaje v tabulce.

_t_search=1.53s, t_llm=5.92s, t_judge=8.94s_

---

## [208] FAITHFUL — Kdo je kontakt na PT Lab?

**Q:** Kdo je kontakt na PT Lab?

**A:** Kontaktní osobou pro **Penetration Testing Laboratory (PT Lab)** je:

- **Ing. Peter Janku Ph.D.**, Technical engineer, Department of Informatics and Artificial Intelligence
- E-mail: **janku@utb.cz**

**Zdroje:**
- [Our Team](https://fai.utb.cz/en/faculty/about-us/structure/faculty-centres-and-other-web-pages/ailab/our-team/)
- [Kontakty](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/ustavy/ustav-pocitacovych-a-komunikacnich-systemu/kontakty/)
- [Kontakty](https://fai.utb.cz/o-fakul

**Reason:** Odpověď asistenta uvádí správné jméno, titul, funkci a e-mail Ing. Petera Janku Ph.D. jako kontakt pro PT Lab, což je úplně podloženo kontextem.

_t_search=1.10s, t_llm=6.78s, t_judge=7.57s_

---

## [209] FAITHFUL — Do kdy je termín ukončení 1. kola přijímacího říze

**Q:** Do kdy je termín ukončení 1. kola přijímacího řízení?

**A:** Pro určení termínu ukončení 1. kola přijímacího řízení je nutné vědět, o který studijní program a akademický rok se jedná, nebo zda se ptáte na bakalářské či magisterské studium.

V kontextu jsou uvedeny tyto termíny:

*   **Bakalářské studium** (akademický rok **2026/2027**): termín ukončení 1. kola je **31. 7. 2026**.
*   **Magisterské studijní programy**:
    *   akademický rok **2025/2026**: termín ukončení 1. kola je **31. 7. 2025**.
    *   akademický rok **2024/2025**: termín ukončení 1. 

**Reason:** Všechny uvedené termíny ukončení 1. kola přijímacího řízení jsou správně odvozeny z kontextu a odpovídají uvedeným informacím v zdrojích.

_t_search=1.45s, t_llm=20.24s, t_judge=8.50s_

---

## [210] FAITHFUL — Jak se jmenuje sekretářka pro program Bc - BTSM?

**Q:** Jak se jmenuje sekretářka pro program Bc - BTSM?

**A:** Tajemníkem pro komisi pro opravné státní závěrečné zkoušky (v kontextu uvedeno u programu **BTSM Bc, Mgr.**) je **Ing. Michaela Mikuličová**.

**Zdroje:**
- [## Bakalářský a magisterský studijní obor | ## Bezpečnostní technologie, systémy a management | ## BTSM Bc, Mgr. ## Komise zelená 10. 9. 2019](https://fai.utb.cz/?mdocs-file=14273#page=1)
- [## PŘEHLED SCHVÁLENÝCH TÉMAT PRACÍ PRO STUDIJNÍ PROGRAM BTSM-Bc - ak. rok 2021/22 | **Vedoucí práce Název práce: Anotace práce: Rezervace studenta** | 

**Reason:** Tvrzení, že tajemníkem pro komisi pro opravné státní závěrečné zkoušky je **Ing. Michaela Mikuličová**, je přímo uvedeno v kontextu.

_t_search=1.35s, t_llm=6.35s, t_judge=8.68s_

---

## [211] PARTIAL — Na kterém čísle dveří má ústav/sekretářku UBI/?

**Q:** Na kterém čísle dveří má ústav/sekretářku UBI/?

**A:** Ústav/sekretářka **UBI**/ **Jana Garguláková** má v kontextu uvedena tato čísla dveří:

- **51/714**
- **A714**

**Zdroje:**
- [**Program/Obor** **Odkaz na tým v MS Teams** **Klíč pro zápis do týmu** | Mgr - ***AŘIP*** **BP/DP + SZZ 2023 - UART** **mzu4ms2** | Mgr - ***BTSM*** **BP/DP + SZZ 2023 - UEM** **dza6s1p** (magistersk](https://fai.utb.cz/?mdocs-file=22007#page=3)
- [**[DŮLEŽITÉ] nejpozději do pátku 4. 12. 2020**. **[DŮLEŽITÉ] Nemusí se čekat na schválení tématu garantem oboru, garant ob

**Reason:** Číslo dveří **A714** není v kontextu uvedeno, pouze **51/714** je v několika zdrojích potvrzeno.

_t_search=1.37s, t_llm=6.96s, t_judge=8.93s_

---

## [212] FAITHFUL — Jaké je telefonní číslo prodekana pro bakalářské s

**Q:** Jaké je telefonní číslo prodekana pro bakalářské studium a propagaci?

**A:** Telefonní číslo pro **Ing. Stanislav Kovář, Ph.D.**, proděkana pro bakalářské studium a propagaci, je **+420 576 035 277**.

**Zdroje:**
- [Proděkan pro bakalářské studium a propagaci](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/akademicti-funkcionari/prodekan-pro-bakalarske-studium-a-propagaci/)
- [Kontakty](https://fai.utb.cz/studium/studijni-oddeleni/kontakty/)
- [Kontakty](https://fai.utb.cz/o-fakulte/propagace/kontakty/)
- [Kontakty](https://fai.utb.cz/kontakty/)
- [**Proděkan

**Reason:** Telefonní číslo +420 576 035 277 pro Ing. Stanislav Kovář, Ph.D., proděkana pro bakalářské studium a propagaci, je několikrát uvedeno v kontextu.

_t_search=1.42s, t_llm=7.24s, t_judge=9.67s_

---

## [213] PARTIAL — Kdy jsou úřední hodiny na Fakultě aplikované infor

**Q:** Kdy jsou úřední hodiny na Fakultě aplikované informatiky UTB ve Zlíně?

**A:** Úřední hodiny studijního oddělení na **Fakultě aplikované informatiky UTB ve Zlíně** se liší podle typu studia:

**Studium bakalářských studijních programů v prezenční formě studia:**
- **Pondělí**: —
- **Úterý**: **08:00 - 11:00** a **13:00 - 14:30**
- **Středa**: **08:00 - 11:00** a **13:00 - 14:30**
- **Čtvrtek**: —
- **Pátek**: **08:00 - 11:00** a **13:00 - 14:30**

**Studium bakalářských studijních programů v kombinované formě studia:**
- **Pondělí**: —
- **Úterý**: **08:00 - 11:00** a **13

**Reason:** Odpověď obsahuje informaci o úředních hodinách v období prázdnin, která není podložená kontextem — v kontextu není zmíněno, že by úřední hodiny v období prázdnin byly omezeny pouze na dny úterý, středa, čtvrtek.

_t_search=1.46s, t_llm=42.41s, t_judge=11.07s_

---

## [214] FAITHFUL — Jaký je odborné zaměření Ing. Tomáše Kadavého, Ph.

**Q:** Jaký je odborné zaměření Ing. Tomáše Kadavého, Ph.D.?

**A:** Odborné zaměření **Ing. Tomáše Kadavého, Ph.D.** zahrnuje:

*   Vývoj, modifikace a benchmarking metaheuristik, hejnových a evolučních algoritmů.
*   Základní výzkum v oblasti metaheuristické optimalizace.
*   Aplikace metod metaheuristické optimalizace v praxi.

**Zdroje:**
- [Ing. Tomáš Kadavý, Ph.D.](https://fai.utb.cz/contacts/ing-tomas-kadavy-ph-d/)
- [Ing. Tomáš Kadavý, Ph.D.](https://fai.utb.cz/en/contacts/ing-tomas-kadavy-ph-d-2/)
- [Multiplatformní programování | **Ing. Tomáš Kadavý** |

**Reason:** Všechny uvedené body odpovědi (vývoj, modifikace a benchmarking metaheuristik, hejnových a evolučních algoritmů, základní výzkum v oblasti metaheuristické optimalizace, aplikace metod metaheuristické optimalizace v praxi) jsou přímo podloženy kontextem.

_t_search=1.50s, t_llm=9.25s, t_judge=9.92s_

---

## [215] FAITHFUL — Jaké je jméno fakulty, ve které je studijní progra

**Q:** Jaké je jméno fakulty, ve které je studijní program Bezpečnostní technologie, systémy a management (Ph.D.)?

**A:** Studijní program **Bezpečnostní technologie, systémy a management (Ph.D.)** probíhá na **Fakultě aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně**.

**Zdroje:**
- [Studijní program: Bezpečnostní technologie, systémy a management (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/bezpecnostni-technologie-systemy-a-management-phd/)
- [Studijní program: Bezpečnostní technologie, systémy a management (Ph.D.)](https://www.utb.cz/vyhledavac-oboru/bezpecnostni-technologie-systemy-a-management-p

**Reason:** Odpověď správně uvádí, že studijní program probíhá na Fakultě aplikované informatiky (FAI), Univerzita Tomáše Bati ve Zlíně, což je informace přímo uvedená v kontextu.

_t_search=1.42s, t_llm=6.83s, t_judge=8.99s_

---

## [216] FAITHFUL — Kdo vede oddělení pro mezinárodní vztahy?

**Q:** Kdo vede oddělení pro mezinárodní vztahy?

**A:** Oddělení mezinárodních vztahů vede:

**prof. Ing. Martin Hromada, Ph.D.** (**Proděkan pro mezinárodní vztahy**)

**Zdroje:**
- [Oddělení mezinárodních vztahů](https://fai.utb.cz/o-fakulte/zakladni-informace/struktura/celofakultni-pracoviste/oddeleni-mezinarodnich-vztahu/)
- [# 6 Pracoviště děkanátu **Útvary děkanátu**](https://fai.utb.cz/?mdocs-file=33977#page=15)
- [International Relations Department](https://fai.utb.cz/en/faculty/about-us/structure/faculty-workplaces/international-relations-de

**Reason:** Tvrzení, že oddělení mezinárodních vztahů vede prof. Ing. Martin Hromada, Ph.D. jako proděkan pro mezinárodní vztahy, je plně podloženo kontextem.

_t_search=1.30s, t_llm=6.23s, t_judge=9.10s_

---

## [217] FAITHFUL — Jak se nazývá doprovodný program ve vstupní hale?

**Q:** Jak se nazývá doprovodný program ve vstupní hale?

**A:** Doprovodný program ve vstupní hale obsahuje **studentský koutek**, kde si bude možné popovídat se současnými studenty.

**Zdroje:**
- [Den otevřených dveří 2024](https://fai.utb.cz/aktuality-akce/den-otevrenych-dveri-2024/)
- [Den otevřených dveří 2025](https://fai.utb.cz/aktuality-akce/den-otevrenych-dveri-2025-2/)
- [Den otevřených dveří na FAI](https://fai.utb.cz/aktuality-akce/den-otevrenych-dveri-na-fai/)
- [Den otevřených dveří 2026](https://fai.utb.cz/aktuality-akce/den-otevrenych-dveri-2

**Reason:** Tvrzení, že doprovodný program ve vstupní hale obsahuje studentský koutek, kde je možné popovídat se současnými studenty, je přímo podloženo kontextem.

_t_search=1.35s, t_llm=5.55s, t_judge=8.88s_

---

## [218] UNFAITHFUL — Do kdy proběhne den otevřených dveří na FAI?

**Q:** Do kdy proběhne den otevřených dveří na FAI?

**A:** V závislosti na konkrétním termínu, který jste měl na mysli, může být konec akce následující:

*   Den otevřených dveří dne **7. 2. 2026** proběhne do **13:00**.
*   Den otevřených dveří dne **10. 11. 2023** proběhne do **16:00**.
*   Den otevřených dveří dne **10. 2. 2024** proběhne do **16:00**.
*   Den otevřených dveří dne **26. 1. 2023** proběhne do **16:00**.

**Zdroje:**
- [Den otevřených dveří na FAI](https://fai.utb.cz/aktuality-akce/den-otevrenych-dveri-na-fai/)
- [Den otevřených dveří 

**Reason:** Odpověď uvádí datum 10. 2. 2024, což není uvedeno v kontextu, ale datum 10. 2. 2024 není zmíněno v žádném z poskytnutých zdrojů.

_t_search=1.35s, t_llm=13.98s, t_judge=9.54s_

---

## [219] FAITHFUL — Kdo je vedoucím Programming Support Centre?

**Q:** Kdo je vedoucím Programming Support Centre?

**A:** Vedoucím Programming Support Centre je **Ing. Tomáš Vogeltanz, Ph.D.**

**Zdroje:**
- [Kontakt](https://fai.utb.cz/psc/kontakt/)
- [RÁBEL, D.: Vývoj komunikačního bota pro Programming Support Centre. Bakalářská práce, Zlín, 2021. Vedoucí b.p.: Ing. | Tomáš Vogeltanz, Ph.D. | ŘEZNÍK, J.: Výukové úlohy pro robotické rameno Dobot. Ba](https://fai.utb.cz/?mdocs-file=27627#page=54)
- [Doc. Gazdoš se dotázal na provoz Programming Support Centre. Děkan FAI | odpověděl, že v průběhu LS 2019/20 bude zahá

**Reason:** Tvrzení, že vedoucím Programming Support Centre je Ing. Tomáš Vogeltanz, Ph.D., je přímo uvedeno v kontextu.

_t_search=1.35s, t_llm=4.25s, t_judge=6.52s_

---

## [220] FAITHFUL — V jakých jazycích je výuka předmětu Vývoj počítačo

**Q:** V jakých jazycích je výuka předmětu Vývoj počítačových her?

**A:** Výuka předmětu **Vývoj počítačových her** (Unity, **C#**) probíhá v **češtině** i **angličtině**.

**Zdroje:**
- [Ing. Tomáš Vogeltanz, Ph.D.](https://fai.utb.cz/contacts/ing-tomas-vogeltanz-ph-d/)
- [AK9VH Vývoj počítačových her Tomáš Vogeltanz Pan doktor Vogeltanz ma velmi dobré znalostí v programování Děkuji za komentář. Pokusím se o zvýšení hlasitosti (s tím mám | v C#, což je z jeho přednášek ](https://fai.utb.cz/?mdocs-file=33272#page=8)
- [Předseda/člen Oborové rady DSP. 2/1 | Předseda/čl

**Reason:** Tvrzení, že výuka probíhá v češtině i angličtině, je přímo podloženo informací z kontextu.

_t_search=1.43s, t_llm=5.62s, t_judge=8.06s_

---

## [221] FAITHFUL — Na jakém čísle dveří je Irena Vopatřilová?

**Q:** Na jakém čísle dveří je Irena Vopatřilová?

**A:** Irena Vopatřilová se nachází na následujících číslech dveří:

- **51/714**
- **A 714 (7.patro)**

**Zdroje:**
- [obracejte na adresu stag@utb.cz (uvádějte své osobní číslo, jméno, příjmení, fakultu, obor a | rok studia ***a hlavně popis problému, nikdy neuvádějte své rodné číslo!***). | 15. Nejčastější dotazy a ](https://fai.utb.cz/?mdocs-file=8804#page=5)
- [**Program/Obor** **Odkaz na tým v MS Teams** **Klíč pro zápis do týmu** | Mgr - ***AŘIP*** **BP/DP + SZZ 2023 - UART** **mzu4ms2** | Mgr -

**Reason:** Odpověď obsahuje čísla dveří, která jsou v kontextu uvedena pro Irenu Vopatřilovou.

_t_search=1.52s, t_llm=6.49s, t_judge=8.66s_

---

## [222] FAITHFUL — Do kdy je opravný termín SZZ pro studenty bakalářs

**Q:** Do kdy je opravný termín SZZ pro studenty bakalářských a magisterských studijních programů v ak. roce 2022/23?

**A:** Pro studenty bakalářských a magisterských studijních programů v ak. roce **2022/23** platí tyto termíny:

- Písemná žádost o konání SZZ v září **2023** musí být podána nejpozději do pátku **21. 7. 2023**.
- Přihlášku ke SZZ a **BP/DP** se všemi náležitostmi musí studenti odevzdat nejpozději do pátku **25. 8. 2023**.

**Zdroje:**
- [RD/11/23 Opravný termín SZZ pro studenty bakalářských a magisterských studijních programů v ak. roce 2022/23 str. 2/2](https://fai.utb.cz/?mdocs-file=28110#page=2)
- 

**Reason:** Všechny uvedené termíny (21. 7. 2023 a 25. 8. 2023) jsou přesně uvedeny v kontextu pro akademický rok 2022/23.

_t_search=1.39s, t_llm=11.88s, t_judge=9.33s_

---

## [223] FAITHFUL — Do kdy je odevzdána bakalářská práce v akademickém

**Q:** Do kdy je odevzdána bakalářská práce v akademickém roce 2023/2024?

**A:** Pro akademický rok **2023/2024** je v kontextu uvedeno:

- **květen-červen 2024**: Odevzdání bakalářské a diplomové práce – nejpozději však **14 dní** před termínem státních závěrečných zkoušek (**SZZ**).

**Zdroje:**
- [jen UTB ) ve studijních programech bakalářského a magisterského studia na Fakultě | aplikované informatiky (dále jen FAI ) a navazuje na Rozhodnutí rektora č. 8/2022 - | Rámcový časový plán výuky na U](https://fai.utb.cz/?mdocs-file=23571#page=1)
- [programech bakalářského a mag

**Reason:** Odpověď asistenta správně uvádí, že bakalářská práce je odevzdávána nejpozději 14 dní před termínem státních závěrečných zkoušek, což je informace přímo uvedená v kontextu.

_t_search=1.31s, t_llm=8.67s, t_judge=9.79s_

---

## [224] FAITHFUL — Jak se jmenuje profesořka jmenovaná v roce 2013?

**Q:** Jak se jmenuje profesořka jmenovaná v roce 2013?

**A:** V roce **2013** byla jmenována profesorka:

- **prof. Ing. Dagmar Janáčová, CSc.** (obor **Řízení strojů a procesů**)

**Zdroje:**
- [Ukončená řízení](https://fai.utb.cz/veda-a-vyzkum/habilitacni-rizeni-a-rizeni-ke-jmenovani-profesorem/ukoncena-rizeni/)
- [Appointed Associate Professors and Professors](https://fai.utb.cz/en/research-and-development/habilitations-and-professorial-appointments/appointed-associate-professors-and-professors/)
- [Regionálního operačního programu střední Morava. Dále 

**Reason:** Odpověď asistenta uvádí jméno profesořky jmenované v roce 2013, které je přímo uvedeno v kontextu.

_t_search=1.58s, t_llm=6.43s, t_judge=7.96s_

---

## [225] FAITHFUL — Jaký je název oblasti profesionálního zájmu prof. 

**Q:** Jaký je název oblasti profesionálního zájmu prof. Ing. Vladimíra Bobála, CSc.?

**A:** Odborné zájmy **prof. Ing. Vladimíra Bobála, CSc.** zahrnují:

- **Adaptivní řídicí systémy**
- **Prediktivní řízení**
- **Identifikace procesů**
- **Řízení systémů s dopravním zpožděním**
- **CAD pro návrh automatických řídicích systémů**
- **Aplikace moderních metod řízení v plastikářském a chemickém průmyslu**

**Zdroje:**
- [prof. Ing. Vladimír Bobál, CSc.](https://fai.utb.cz/contacts/prof-ing-vladimir-bobal-csc/)
- [Člen oborové rady doktorského studijního programu v oboru 2612VO45 Technick

**Reason:** Všechny uvedené odborné zájmy prof. Ing. Vladimíra Bobála, CSc. jsou přímo zmíněny v kontextu.

_t_search=1.50s, t_llm=10.41s, t_judge=7.78s_

---
