# Architektura RAG chatbota FAI UTB

Technický popis celého pipeline od indexace dokumentů po generování odpovědi.

---

## Přehled komponent

| Komponenta | Model / Technologie | Účel |
|---|---|---|
| Dense embedding | `paraphrase-multilingual-mpnet-base-v2` (768-dim) | Sémantické vektory |
| Sparse embedding | `Qdrant/bm25` + lemmatizovaná varianta | Keyword matching |
| Reranker | `jinaai/jina-reranker-v2-base-multilingual` (max 1024 tokenů) | Cross-encoder skórování |
| LLM | `llama3.1:latest` přes Ollama | Generování odpovědí |
| Vektorová DB | Qdrant (lokální souborový režim nebo remote) | Hybrid search + RRF fúze |
| Lemmatizace | simplemma (čeština) | Morfologická normalizace pro BM25 |
| Sentence splitting | NLTK Punkt (čeština) | Dělení textu na chunky |

---

## 1. Indexační pipeline (`update_pipeline.py`)

### Zdroje dat

1. **Webový obsah** - Elasticsearch JSON export (`utb-fai-2025-05-12.json`) obsahující stránky webu FAI
2. **PDF soubory** - stažené z webu FAI (`tools/download_pdfs.py`), zpracované multiprocessingem
3. **Studijní programy** - scrapované z vyhledávače UTB (`scrape_programs.py`), generují umělé chunky

### Postup indexace

1. Načtení JSON exportu a PDF souborů
2. **Inkrementální update** - hash comparison, přeskakuje nezměněné dokumenty
3. Pro každý dokument:
   - Extrakce textu, tabulek, metadat
   - Detekce jazyka, akademického roku, programu
   - Čištění textu (`text_utils.clean_text`)
   - Dělení na chunky (`chunking.py`)
   - Výpočet dense + sparse embeddingů
4. Uložení do Qdrantu s payloadem (metadata)

### Struktura indexu v Qdrantu

- **Kolekce**: `fai_utb`
- **Dense vektory**: 768-dim (MPNET)
- **Sparse vektory**: BM25 + lemmatizovaný BM25 (dva sparse vektory na chunk)
- **Payload**: title, source, url, content_kind, program, academic_year, page_number, post_type, is_archive, tag_text, page_category, chunk_index, total_chunks, ...

---

## 2. Extrakce textu z PDF (`pdf_extraction.py`)

- **Cache**: MD5 hash PDF obsahu, verze cache `PDF_CACHE_VERSION = 3`
- **Multiprocessing**: `Pool` s `cpu_count()` workery
- **Tabulky studijních plánů**:
  - Detekce: hlavička obsahuje "Zkratka" + "Kredity"/"kr."
  - Formátování řádků: kód předmětu, semestr (odvozený z kódu), zakončení (zk/z/kz - rozepsané), kredity, P/S/C
  - Příklad výstupu: `"AP1PA: Programování a algoritmizace | 1. ročník, zimní semestr | Zakončení: zk (zkouška) | Kredity: 8 | P/S/C: 2/0/2"`
- **Expanze zkratek**: zk → "zkouška", kl → "klasifikovaný zápočet", kr. → "Kredity", p → "Přednášky", ...

---

## 3. Chunking (`chunking.py`, `text_utils.py`)

### Parametry

| Parametr | Hodnota |
|---|---|
| `CHUNK_SIZE` | 200 slov |
| `CHUNK_OVERLAP` | 20 slov |
| `MIN_CONTENT_LENGTH` | 100 znaků |
| `TABLE_GROUP_MAX_ROWS` | 15 řádků (max na jeden chunk webové tabulky) |

### Typy chunkování (v pořadí priority)

1. **Prebuilt chunky** - vráceny as-is (např. scrapované programy)
2. **Kalendářní PDF** - parsování na strukturované události (typ, semestr, datum od/do, věta v přirozeném jazyce)
3. **Org stránky jedné osoby** (děkan, proděkan) - split na "aktuální kontakt" a "historie předchůdců"
4. **Kontaktní karty** - multi-person stránky rozděleny na per-person chunky
5. **Section-aware chunking** - dělení podle `content_sections` pokud existují
6. **Tabulky**:
   - Webové tabulky ≤15 řádků → jeden chunk
   - Větší/PDF tabulky → po řádcích (`content_kind='pdf_table_row'`)
7. **Generický text** - sentence-aware chunking (NLTK Punkt, čeština)

### Sentence-aware chunking

- Primární algoritmus: hromadí věty dokud chunk nepřekročí `CHUNK_SIZE` slov
- Overlap: posledních `CHUNK_OVERLAP` slov se přidá na začátek dalšího chunku
- Fallback (pokud NLTK nedostupný): čistý word-window s overlapem

### Chunk prefix

Každý chunk má textový prefix obsahující:
- Název stránky/dokumentu
- Studijní program
- Akademický rok
- Číslo stránky (u PDF)
- Nadpis sekce

Prefix je součástí embeddovaného textu - zlepšuje retrieval tím, že každý chunk nese kontext odkud pochází.

### Validace obsahu (`is_meaningful`)

- Min. 100 znaků
- Dostatečný počet unikátních slov
- Detekce spamu (>30% textu tvořeno jedním slovem → vyřazeno)

---

## 4. Detekce intentu (`intent.py`)

### Rozpoznávané intenty

| Intent | Metoda detekce | Příklad |
|---|---|---|
| Studijní program | Token matching vs. `_FAI_PROGRAMS` (fuzzy prefix, Levenshtein ≤1) | "předměty v SWI" |
| Ročník (1-6) | Regex ("1. ročník") | "předměty 2. ročníku" |
| Stupeň studia | Keyword matching | "bakalářský", "navazující magisterský", "doktorský" |
| Forma studia | Keyword matching | "kombinované", "prezenční" |
| Seznam předmětů | Kombinace klíčových slov + program + ročník | "jaké jsou předměty v SWI Bc 1. ročník" |
| Kontakt na studijní oddělení | Embedding similarity (threshold 0.40) | "telefon na studijní oddělení" |
| Úřední hodiny | Embedding similarity (threshold 0.42) | "kdy má otevřeno studijní oddělení" |
| Konkrétní téma | Embedding similarity vs. 7 anchor vět (threshold 0.45) | "stipendium", "ubytování na koleji" |
| Přijímací řízení | Keyword matching | "přijímačky", "podmínky přijetí" |
| Studijní předpisy | Keyword matching ("kredit" + "postup"/"ročník") | "kolik kreditů potřebuji" |
| Kalendář/semestry | Kombinace subject + date keyword | "kdy začíná zimní semestr" |
| Akademický rok | Regex ("2025/2026") | "rozvrh 2025/26" |
| Novinky | Keyword matching | "aktuality", "novinky na FAI" |
| Program list | Keyword combo | "jaké programy FAI nabízí" |

### Embedding-based detekce

Některé intenty se detekují porovnáním dense vektoru dotazu s anchor větami (cosine similarity). Anchor věty jsou ručně definované vzorové dotazy pro daný intent. Výsledky jsou cachovány přes `@lru_cache`.

### Detekce studijního programu (`_query_program`)

1. Tokenizace dotazu
2. Iterace přes `_FAI_PROGRAMS` (načteno z DB při startu)
3. Filtr šumových názvů (obsahující "forma studia", "akademický rok", ...)
4. Matching: exact prefix (6 znaků) nebo fuzzy prefix (Levenshtein ≤1)
5. Skóre: `matched_tokens / total_prog_tokens`
6. Vrací program pokud skóre ≥ 0.6 NEBO ≥ 2 matchnuté tokeny
7. `@lru_cache(maxsize=32)`

---

## 5. Search pipeline (`search.py`)

Celý vyhledávací pipeline od dotazu po vrácení výsledků:

### Krok 1: Query expansion

- Krátké dotazy (≤5 tokenů) se expandují přes LLM
- Ollama vrátí 3-5 českých synonym/příbuzných termínů
- Příklad: "Kdy je zápis" → `["zápis předmětů", "termín zápisu", "registrace předmětů", "rozvrh"]`
- Timeout: 5 sekund, temperature: 0

### Krok 2: BM25 normalizace dotazu (`_prepare_bm25_query`)

- Přidává základní tvary skloňovaných českých slov
- Používá simplemma pro lemmatizaci
- Fallback: ručně kódovaný slovník `_CZECH_NORM` (20+ párů, např. "bakalářského" → "bakalářský")
- Kontextové expanze:
  - "studijní oddělení" + "kontakt" → přidá `["kontakty", "telefon", "email", "studium@fai.utb.cz"]`
  - "studijní oddělení" + "úřední hodiny" → přidá `["uredni", "hodiny", "oteviraci", "doba"]`
  - Přijímací řízení → přidá `["prijimaci", "rizeni", "podminky", "prijeti"]`
  - Kalendář → přidá `["ZS", "zimni semestr", "LS", "letni semestr", "casovy", "plan", "harmonogram"]`

### Krok 3: Embedding dotazu

- Dense: `embedding_model.encode(query)` → 768-dim vektor
- Sparse: BM25 model na normalizovaný dotaz
- Sparse lemmatizovaný: BM25 model na lemmatizovaný dotaz (simplemma)

### Krok 4: Hybrid RRF fúze (Qdrant)

Reciprocal Rank Fusion kombinuje výsledky ze tří prefetch větví:

| Prefetch | Typ | Limit |
|---|---|---|
| 1 | Dense vektorový search | 300 |
| 2 | Sparse BM25 | 500 |
| 3 | Sparse lemmatizovaný BM25 | 500 |

- Fusion metoda: `Fusion.RRF`
- Výstupní limit: `TOP_K_RESULTS × RRF_LIMIT_MULTIPLIER` = 15 × 8 = **120 kandidátů**

**Jak RRF funguje**: Každý dokument dostane skóre `1/(k + rank)` z každé větve kde se objevil. Skóre se sečtou. Dokumenty s vysokým rankem ve více větvích získají nejvyšší kombinované skóre.

### Krok 5: Filtrování archivů

- Odstraní chunky s `is_archive=true`
- Výjimka: dotaz obsahuje "archiv" nebo "seznam"

### Krok 6: Kontaktní search

- Sekundární vyhledávání cílené na `content_kind='contact_page'`
- Stejná 3-prefetch struktura s menšími limity (30 prefetch, 5 výsledků)
- Výsledky se mergnou s hlavními kandidáty (bez duplicit)

### Krok 7: Cross-encoder reranking

- **Model**: Jina Reranker v2 (multilingual, max 1024 tokenů)
- Top `RERANK_TOP_N = 20` kandidátů se skóruje
- Sigmoid scoring query-document párů
- Výstup: slovník `{point_id → float score}`

### Krok 8: Řazení kandidátů

Sort key (v pořadí priority):
1. CE score (sestupně, pokud dostupné)
2. Authority status (authority stránky první)
3. Shoda programu s dotazem
4. Akademický rok
5. Stupeň studia
6. Ročník
7. Forma studia
8. Page distance penalty (u PDF)

### Krok 9: Authority injection

Předem načtené authority stránky se vkládají na začátek výsledků podle typu dotazu:

| Typ dotazu | Zdroj authority | Počet |
|---|---|---|
| Studijní oddělení | Stránky `/studium/studijni-oddeleni/` | cache |
| Stipendia | Stránky stipendií | cache |
| Přijímací řízení | Stránky `/studium/prijimaci-rizeni/` | cache |
| Studijní program | Chunky odpovídajícího programu | cache |
| Seznam programů | Přehled programů | cache |
| Studijní předpisy | PDF chunky s kredity/postupem | cache |
| Akademický kalendář | Kalendářní chunky | cache |

Authority cache se buduje jedním scrollem celé kolekce při startu, ukládá se do `.authority_cache.json` s fingerprintem (hash všech point IDs).

### Krok 10: Diversity capping

- **Per-source cap**: max 3 chunky z jedné stránky (`MAX_PER_SOURCE`)
- **Per-program cap**: max 5 chunků na program (`MAX_PER_PROGRAM`)
- **Calendar cap**: max 5 chunků na zdroj (`CALENDAR_SOURCE_CAP`)
- Authority stránky caps obcházejí

### Krok 11-15: Speciální post-processing

| Krok | Podmínka | Akce |
|---|---|---|
| Programme pinning | Dotaz cílí program | Doplní chunky daného programu do limitu |
| Study office targeting | Dotaz na studijní oddělení | Připne příslušnou stránku SO |
| Subject list expansion | Dotaz na seznam předmětů + top výsledek je řádek tabulky | Stáhne všechny řádky ze stejného zdroje, seřadí podle `row_index` |
| Office hours expansion | Dotaz na úřední hodiny | Připne všechny chunky ze stránky `/uredni-hodiny/`, max 2 ostatní |
| News post filter | Nalezena org stránka (fakultní orgány) | Odstraní `post_type='post'` chunky, připne org stránku |

### Krok 16-17: Filtrování podle semestru a roku

- **Semestr**: "zimní" → odstraní letní chunky a naopak (i v PDF textu)
- **Akademický rok**: Filtr na `academic_year_start` pokud dotaz specifikuje rok

### Krok 18: Deduplikace studijního oddělení

- Odstraní přehledové chunky SO stránky pokud existují specifičtější sekční chunky

### Krok 19-20: Cross-encoder pruning

Dvě úrovně prahování na CE skóre:

**Kontextový práh** (relativní vůči nejlepšímu skóre):
- Běžné dokumenty: `best_ce - 0.25` (`CE_CONTEXT_MARGIN`)
- Authority dokumenty: `best_ce - 0.35` (`CE_EXTRA_MARGIN`)
- Authority s extra skóre: `best_ce - 0.45`
- Kalendářní události: vždy zachovány

**Absolutní práh**:
- `CE_ABS_FLOOR = 0.20` - pod tímto skóre se dokument vyřadí
- Výjimky: authority stránky a kalendářní události

Fallback: pokud by se vyřadilo vše, zachová se nejlepší výsledek.

### Krok 21: Finální řazení

- Sestupně podle CE skóre

### Krok 22: Single-doc rejection

- Pokud zbyl jen 1 dokument a jeho CE skóre < `CE_ABS_FLOOR` → prázdný výsledek (off-topic dotaz)

### Výstup

`_SearchResults` (list subclass) s atributem `max_ce_score`. Každý dokument je dict s flatten payload fields.

---

## 6. Chatbot (`rag_chatbot.py`)

### Sestavení kontextu (`format_context`)

- Merguje po sobě jdoucí PDF tabulkové řádky ze stejného zdroje do jednoho bloku
- Ke každému chunku přidá metadata: typ zdroje (web/PDF), URL, program, akademický rok, číslo stránky, kategorie, datum modifikace, záhlaví tabulky

### Volání LLM (`ask_ollama`)

| Parametr | Hodnota |
|---|---|
| Endpoint | Ollama `/api/chat` |
| Model | `llama3.1:latest` |
| Temperature | 0.1 |
| Max tokens (`num_predict`) | 1200 |
| Context window (`num_ctx`) | 16384 |
| Top-p | 0.9 |
| Repeat penalty | 1.1 |
| Streaming | Ano (token-by-token) |

### System prompt

LLM má striktní instrukce:
- Odpovídat **pouze** na základě poskytnutého kontextu
- Odmítnout off-topic dotazy
- Při low confidence (CE skóre < `MIN_CE_RELEVANCE = 0.15`) přidána poznámka o zvýšené přísnosti

### Rejection logika

| Podmínka | Reakce |
|---|---|
| `max_ce_score < MIN_CE_REJECT (0.08)` | Hard rejection - žádná odpověď |
| `max_ce_score < MIN_CE_RELEVANCE (0.15)` | Low confidence - LLM upozorněno na přísnost |
| Multi-program subject query bez specifikace | Výzva k upřesnění programu |

---

## 7. Authority systém (`authority.py`)

### Účel

Zajišťuje, že pro dotazy na klíčová témata (studijní oddělení, přijímací řízení, programy, kalendář, studijní předpisy) se vždy vrátí relevantní autoritativní stránky, i kdyby je hybrid search nenašel.

### Jak funguje

1. **Při startu**: Jeden scroll celé Qdrant kolekce
2. **Klasifikace**: Každý chunk se vyhodnotí podle URL a obsahu:
   - `/studium/studijni-oddeleni/` → authority SO
   - `/studium/prijimaci-rizeni/` → authority přijímačky
   - Programy se extrahují z payloadu
   - Kalendářní chunky se identifikují + doplní všechny chunky ze stejného PDF
   - Studijní předpisy: hardcoded doc IDs + "kredit" + "postup/ročník/průběh/kontrola"
3. **Cache**: Uloženo do `.authority_cache.json` s fingerprintem kolekce
4. **Invalidace**: Fingerprint = hash všech point IDs v kolekci

### Ranking heuristiky

**Sort key** pro kandidáty (authority):
- Shoda programu s dotazem
- Shoda stupně studia
- Shoda ročníku
- Forma studia (penalty 0 pokud match, 1 pokud mismatch)
- Page distance penalty (u PDF: `|page_num - study_year|`)

**Focus funkce**:
- `_focus_study_office_candidates`: Filtruje na auth SO stránky + volitelně dočasná oznámení
- `_focus_program_candidates`: Kaskádové fallbacky (exact match → stupeň studia → cokoliv)

---

## 8. Klíčové parametry na jednom místě (`config.py`)

```
TOP_K_RESULTS           = 15    # Finální počet výsledků
MIN_DENSE_SIMILARITY    = 0.42  # Min cosine similarity pro dense search
RERANK_TOP_N            = 20    # Kolik kandidátů se skóruje cross-encoderem
MIN_CE_RELEVANCE        = 0.15  # Práh pro low-confidence warning
MIN_CE_REJECT           = 0.08  # Práh pro hard rejection
DENSE_PREFETCH_LIMIT    = 300   # Dense prefetch
SPARSE_PREFETCH_LIMIT   = 500   # BM25 prefetch
RRF_LIMIT_MULTIPLIER    = 8     # RRF výstup = TOP_K × 8
CONTACT_PREFETCH_LIMIT  = 30    # Kontaktní prefetch
CONTACT_RESULT_LIMIT    = 5     # Kontaktní výsledky
CALENDAR_SOURCE_CAP     = 5     # Max chunků na kalendářní zdroj
CE_CONTEXT_MARGIN       = 0.25  # CE margin od nejlepšího skóre
CE_EXTRA_MARGIN         = 0.35  # Širší margin pro authority
CE_ABS_FLOOR            = 0.20  # Absolutní minimum CE skóre
MAX_PER_SOURCE          = 3     # Max chunků z jedné stránky
MAX_PER_PROGRAM         = 5     # Max chunků na program
```

---

## 9. Testování (`test_retrieval.py`)

50 regression testů pokrývající:
- Autoritativní stránky (děkan, úřední hodiny, kontakty)
- Dotazy na konkrétní programy (SWI Bc., IT Mgr., ...)
- Dotazy na seznamy předmětů (skloňované tvary)
- Přijímací řízení, stipendia, studijní předpisy
- Kalendář/semestry
- Off-topic rejection

Každý test definuje:
- `source_must_include` - požadované zdroje ve výsledcích
- `source_any_of` - alternativní přijatelné zdroje
- `source_must_not_dominate` - max 40% výsledků z jednoho zdroje
- `primary_must_include` - program v top výsledku
- `answer_must_contain` / `answer_must_not_contain` - kontrola textu odpovědi (s `--full`)

Spouštění: `python test_retrieval.py --full --log`

---

## Diagram pipeline

```
Uživatel → Dotaz
              │
              ▼
     ┌─────────────────┐
     │  Intent detekce  │  (program, ročník, stupeň, forma, typ dotazu)
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │ Query expansion  │  (LLM synonyma pro krátké dotazy)
     │ BM25 normalizace │  (lemmatizace, kontextové expanze)
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │   Embedding      │  Dense (MPNET 768d) + 2× Sparse (BM25 + lemma)
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Qdrant RRF      │  3 prefetch větve → Reciprocal Rank Fusion → 120 kandidátů
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Cross-encoder   │  Jina Reranker v2 → top 20 skórováno
     │  reranking       │
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Authority       │  Injekce předem cachovaných autoritativních chunků
     │  injection       │
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Post-processing │  Diversity caps, programme pinning, subject expansion,
     │                  │  semester filter, CE pruning, absolute floor
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Context         │  Formátování chunků s metadaty, merge tabulkových řádků
     │  assembly        │
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Ollama LLM      │  llama3.1, temp=0.1, ctx=16384, streaming
     │  (odpověď)       │
     └────────┬────────┘
              │
              ▼
         Odpověď uživateli + seznam zdrojů
```
