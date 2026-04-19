# Architektura RAG chatbota FAI UTB

Technický popis celého pipeline od indexace dokumentů po generování odpovědi.

---

## Přehled komponent

| Komponenta | Model / Technologie | Účel |
|---|---|---|
| Dense embedding | `BAAI/bge-m3` (1024-dim) via remote API + lokální CPU fallback (`bge_client.py`) | Sémantické vektory |
| Sparse embedding | `Qdrant/bm25` + lemmatizovaná varianta | Keyword matching |
| Reranker | `jinaai/jina-reranker-v2-base-multilingual` (max 1024 tokenů) | Cross-encoder skórování |
| LLM | `llama3.1:latest` přes Ollama | Generování odpovědí |
| Vektorová DB | Qdrant (remote server 127.0.0.1:6333) | Hybrid search + RRF fúze |
| Lemmatizace | simplemma (čeština) | Morfologická normalizace pro BM25 |
| Sentence splitting | NLTK Punkt (čeština) | Dělení textu na chunky |

---

## 1. Indexační pipeline (`update_pipeline.py`)

### Zdroje dat

1. **Webový obsah** - Elasticsearch JSON export (`utb-fai-2025-05-12.json`) obsahující stránky webu FAI
2. **PDF soubory** - automaticky stažené pipeline na základě `backend/data/scraped/pdf_urls.txt` (modul `ingest/pdf_download.py`, skip-on-exists), zpracované multiprocessingem
3. **Studijní programy** - scrapované z vyhledávače UTB (`scrape_programs.py`), generují umělé chunky

### Postup indexace

1. Auto-download chybějících PDFek (lze přeskočit přes `--no-download-pdfs`)
2. Načtení JSON exportu a PDF souborů
3. **Inkrementální update** - hash comparison, přeskakuje nezměněné dokumenty
4. Pro každý dokument:
   - Extrakce textu, tabulek, metadat
   - Detekce jazyka, akademického roku, programu
   - Čištění textu (`text_utils.clean_text`)
   - Dělení na chunky (`chunking.py`)
   - **Kontextuální prefixy** — pokud existuje `contextual_descriptions.json` (generovaný skriptem `contextual_index.py`), pipeline načte LLM-generované popisy a prepend je k narativním chunkům ve formátu `[KONTEXT: ...]` pomocí `chunking.prepend_context()`. Prefix se vkládá za existující metadata hlavičku chunku.
   - Výpočet dense embeddingů (BGE-M3 via remote API, `bge_client.BgeM3Embedder`) + sparse embeddingů (BM25 + lemmatizovaný BM25)
5. Uložení do Qdrantu s payloadem (metadata)

### Komponenty pipeline

- **`update_pipeline.py`** — hlavní orchestrační skript: načítá data, chunkuje, embedduje, upsertuje
- **`contextual_index.py`** — generuje `contextual_descriptions.json` s LLM-generovanými popisy chunků pro kontextuální retrieval
- **`bge_client.py`** — BGE-M3 embedding klient (remote API s retry + lokální CPU fallback)
- **`scrape_programs.py`** — scrapuje studijní programy z UTB finder, generuje umělé chunky

### Struktura indexu v Qdrantu

- **Kolekce**: `fai_utb_bge` (legacy E5 kolekce `fai_utb` zachována jako cold backup)
- **Dense vektory**: 1024-dim (BGE-M3 via remote API)
- **Sparse vektory**: BM25 + lemmatizovaný BM25 (dva sparse vektory na chunk)
- **Kvantizace**: INT8 scalar quantization (always_ram=True)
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
| `CHUNK_SIZE` | 250 slov |
| `CHUNK_OVERLAP` | 30 slov |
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

Některé intenty se detekují porovnáním dense vektoru dotazu (BGE-M3, raw text bez prefixu) s anchor větami (cosine similarity). Anchor věty jsou ručně definované vzorové dotazy pro daný intent. Výsledky jsou cachovány přes `@lru_cache`.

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

Celý vyhledávací pipeline od dotazu po vrácení výsledků. Po rank-sweep cleanup (2026-04-11) zůstalo pouze 5 heuristik (z původních 30):

| Heuristika | Popis |
|---|---|
| `h1_query_expansion` | LLM synonym expansion pro krátké dotazy (≤7 tokenů) |
| `h3_contact_side_search` | Sekundární vyhledávání cílené na kontaktní stránky |
| `h5_admin_contact_ce` | CE rescoring admin/kontaktních side-search výsledků |
| `orgpage_injection` | Preferuje org stránky před news posty |
| `ce_pipeline` | CE pruning + source expansion pro LLM kontext |

Funkce `search_documents(query, n_results, disabled)` přijímá parametr `disabled: frozenset[str]` pro ablation eval — heuristiky v této množině se přeskočí.

### Krok 1: Query expansion

- Krátké dotazy (≤7 tokenů) se expandují přes LLM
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

- Dense: `embedding_model.encode([query])` → 1024-dim vektor (BGE-M3, raw text bez prefixu)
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
- Výstupní limit: `TOP_K_RESULTS × RRF_LIMIT_MULTIPLIER` = 12 × 8 = **96 kandidátů**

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
- Top `RERANK_TOP_N = 20` kandidátů se skóruje (limit daný 4GB VRAM)
- Sigmoid scoring query-document párů
- Výstup: slovník `{point_id → float score}`

### Krok 8: Řazení kandidátů

Čisté sestupné řazení podle CE skóre. Kandidáti bez CE skóre padají na konec (sentinel -999).

### Krok 9: Diversity capping

- **Per-source cap**: max 3 chunky z jedné stránky (`MAX_PER_SOURCE`)
- Jednoduchý dedup průchod — žádné per-program ani calendar capy

### Krok 10: News-post filter (`orgpage_injection`)

- Pokud je nalezena org stránka (fakultní orgány, `page_category` in `{'faculty_organs', 'staff'}`) a její CE skóre je vyšší než medián CE skóre news postů, odstraní se `post_type='post'` chunky
- Org stránka se vloží na začátek výsledků

### Krok 11: CE pipeline (`ce_pipeline`)

Pokud je heuristika `ce_pipeline` aktivní (default):

**Batch CE scoring**: V jednom CE callu se skórují všechny dosud neskórované chunky — jak ty v `diverse`, tak potenciální expansion kandidáti (chunky ze zdrojů zastoupených v diverse).

**CE pruning** — kombinované prahování CE skóre v jednom průchodu:

- **Authority stránky**: score >= `CE_AUTHORITY_FLOOR` (0.10)
- **Extra-scored non-authority**: score >= max(`best_ce - CE_EXTRA_MARGIN`, `CE_ABS_FLOOR`)
- **Běžné dokumenty**: score >= max(`best_ce - CE_CONTEXT_MARGIN`, `CE_ABS_FLOOR`)
- **Kalendářní události**: vždy zachovány

Fallback: pokud by se vyřadilo vše, zachová se nejlepší výsledek.

**CE-aware source expansion**: Po pruningu se doplní chunky ze zdrojů přeživších pruning, pokud jejich CE skóre překročí floor. Žádný další `reranker.predict()` call — všechny skóre jsou z batch callu výše.

**Band-based sort**: Finální řazení podle CE skóre zaokrouhleného na pásy 0.1 (aby drobný CE rozdíl nepreferoval starší verzi dokumentu). Sekundárně: novější akademický rok napřed. Authority chunky jsou vždy první.

### Krok 12: Single-doc rejection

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

Po rank-sweep cleanup (2026-04-11) slouží authority systém primárně jako **cache** pro heuristiku `h5_admin_contact_ce` (CE rescoring admin/kontaktních side-search výsledků). Dřívější injekční logika (h6-h13, 8 loaderů `_load_*_authority_points`, sort key `_candidate_sort_key`, focus funkce) byla odstraněna.

### Aktuální obsah modulu

1. **Payload helper funkce** — `_payload_program`, `_payload_year_start`, `_payload_matches_program`, `_payload_matches_degree_level`, `_payload_matches_study_year`, `_payload_study_form`, `_payload_page_distance_penalty`, `_query_overlap_score` atd.
2. **Predikáty autoritativních stránek** — `_is_authoritative_study_office_page`, `_is_authoritative_admissions_page`, `_is_temporary_study_office_notice`, `_is_study_rules_chunk` atd.
3. **Authority cache** — budování a načítání cache z `.authority_cache.json`
4. **Konstanty** — `_ORG_PAGE_CATEGORIES` (používá search.py pro orgpage_injection)

### Authority cache

1. **Při startu**: Jeden scroll celé Qdrant kolekce
2. **Klasifikace**: Každý chunk se vyhodnotí podle URL a obsahu:
   - `/studium/studijni-oddeleni/` → authority SO
   - `/studium/prijimaci-rizeni/` → authority přijímačky
   - Programy se extrahují z payloadu
   - Kalendářní chunky se identifikují + doplní všechny chunky ze stejného PDF
   - Studijní předpisy: hardcoded doc IDs (`_STUDY_RULES_DOC_IDS`)
3. **Cache**: Uloženo do `.authority_cache.json` s fingerprintem kolekce a `AUTHORITY_CACHE_VERSION`
4. **Invalidace**: Fingerprint = hash všech point IDs v kolekci

---

## 8. Klíčové parametry na jednom místě (`constants.py`)

Všechny tuning parametry jsou definovány v `constants.py` (single source of truth). Ostatní moduly importují z tohoto souboru.

### Search a reranking

```
TOP_K_RESULTS           = 12    # Finální počet výsledků
RERANK_TOP_N            = 20    # Kolik kandidátů se skóruje cross-encoderem (40 hanguje na 4GB VRAM)
ADMIN_RERANK_CAP        = 30    # Horní limit pro admin-query reranking pool
DENSE_PREFETCH_LIMIT    = 300   # Dense prefetch
SPARSE_PREFETCH_LIMIT   = 500   # BM25 prefetch
RRF_LIMIT_MULTIPLIER    = 8     # RRF výstup = TOP_K × 8
CONTACT_PREFETCH_LIMIT  = 30    # Kontaktní prefetch
CONTACT_RESULT_LIMIT    = 5     # Kontaktní výsledky
MAX_PER_SOURCE          = 3     # Max chunků z jedné stránky
MAX_PER_PROGRAM         = 5     # Max chunků na program
```

### Relevance thresholds

```
MIN_CE_RELEVANCE        = 0.15  # Práh pro low-confidence warning
MIN_CE_REJECT           = 0.15  # Práh pro hard rejection
CE_CONTEXT_MARGIN       = 0.30  # CE margin od nejlepšího skóre
CE_EXTRA_MARGIN         = 0.40  # Širší margin pro authority
CE_ABS_FLOOR            = 0.20  # Absolutní minimum CE skóre
CE_AUTHORITY_FLOOR      = 0.10  # Minimum CE skóre pro authority chunky
```

### Embedding a reranker modely

```
EMBEDDING_MODEL_NAME    = "BAAI/bge-m3"     # 1024-dim, raw text (bez prefixu)
SPARSE_MODEL_NAME       = "Qdrant/bm25"
RERANKER_MODEL_NAME     = "jinaai/jina-reranker-v2-base-multilingual"
RERANKER_MAX_LENGTH     = 1024              # tokenů
RERANKER_TEXT_CHARS     = 1500              # znaků textu poslaných do CE
```

### BGE-M3 remote API

```
BGE_M3_API_URL_DEFAULT  = "http://34.68.72.138:8000/embed"
BGE_M3_API_TIMEOUT      = 120   # sekund
BGE_M3_API_BATCH_SIZE   = 8     # textů na API call
```

### Chunking

```
CHUNK_SIZE              = 250   # slov
CHUNK_OVERLAP           = 30    # slov overlap
SECTION_CHUNK_SIZE      = 500   # slov – section-aware chunking
MIN_CONTENT_LENGTH      = 100   # znaků – minimum meaningful content
TABLE_GROUP_MAX_ROWS    = 15    # max řádků v jednom web-table chunku
```

### Intent detection thresholds

```
SPECIFIC_TOPIC_THRESHOLD = 0.60  # cosine sim pro specific-topic (BGE-M3 range: 0.25-0.78)
OFFICE_HOURS_THRESHOLD   = 0.77  # cosine sim pro office-hours (BGE-M3 range: 0.27-0.93)
CONTACT_QUERY_THRESHOLD  = 0.57  # cosine sim pro contact (BGE-M3 range: 0.27-0.76)
```

### Qdrant

```
COLLECTION_NAME             = "fai_utb_bge"     # produkční BGE-M3 kolekce
COLLECTION_NAME_LEGACY_E5   = "fai_utb"         # legacy E5 cold backup
AUTHORITY_CACHE_VERSION     = 7
CHUNK_SCHEMA_VERSION        = 7
INDEXING_BATCH_SIZE         = 32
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
     │   Embedding      │  Dense (BGE-M3 1024d) + 2× Sparse (BM25 + lemma)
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
     │  Post-processing │  Source dedup (MAX_PER_SOURCE), orgpage injection,
     │                  │  CE pruning, source expansion, band-based sort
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
