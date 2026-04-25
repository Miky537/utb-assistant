import type { Source } from '@/types/api'

export interface DemoResponse {
  keywords: string[]
  answer: string
  sources: Source[]
  // Optional alternative phrasings; emitted as a 'rephrasings' stream event
  // by MockChatApi so the abstention chips path can be exercised without a
  // real backend.
  rephrasings?: string[]
}

export const demoResponses: DemoResponse[] = [
  {
    keywords: [
      'prijeti',
      'prijimaci',
      'podminky prijeti',
      'jak se prihlasit',
      'prihlaska',
      'prijmacky',
    ],
    answer: `**Přijímací řízení na FAI UTB pro akademický rok 2026/2027:**

- **Přihláška:** podává se elektronicky přes e-přihlášku UTB do **28. 2. 2026**
- **Poplatek:** 690 Kč (bezhotovostně na účet univerzity)
- **Bakalářské studium:** přijetí bez přijímací zkoušky, pouze na základě studijních výsledků ze SŠ
- **Navazující magisterské studium:** přijetí na základě průměru z bakalářského studia; u některých programů je navíc pohovor
- **Doktorské studium:** ústní přijímací zkouška a obhajoba výzkumného záměru

Pro aktuální podmínky doporučuji zkontrolovat stránky fakulty.`,
    sources: [
      {
        title: 'Přijímací řízení — FAI UTB',
        url: 'https://fai.utb.cz/studium/prijimaci-rizeni/',
      },
      {
        title: 'E-přihláška UTB',
        url: 'https://eprihlaska.utb.cz/',
      },
    ],
  },
  {
    keywords: ['skolne', 'poplatek', 'platba', 'cena', 'kolik stoji', 'cesky jazyk'],
    answer: `**Poplatky za studium na FAI UTB:**

- **Studium v českém jazyce:** v akreditovaných programech je **bezplatné** pro standardní dobu studia
- **Překročení standardní doby:** poplatek **17 100 Kč za každých dalších 6 měsíců** studia
- **Druhé a další studium:** 9 400 Kč za akademický rok
- **Studium v cizím jazyce (angličtina):** 2 500 € / akademický rok

Poplatky jsou stanoveny rektorátem a mohou se rok od roku měnit. Konkrétní částky pro aktuální rok najdete na webu UTB.`,
    sources: [
      {
        title: 'Poplatky spojené se studiem — UTB',
        url: 'https://www.utb.cz/studium/poplatky-spojene-se-studiem/',
      },
    ],
  },
  {
    keywords: [
      'harmonogram',
      'semestr',
      'zkouskove',
      'kdy zacina',
      'kdy konci',
      'akademicky rok',
      'rozvrh',
      'vyuka',
    ],
    answer: `**Akademický rok 2026/2027 — harmonogram FAI:**

**Zimní semestr:**
- Zápis: 15. – 19. 9. 2026
- Výuka: 22. 9. – 19. 12. 2026
- Zkouškové období: 5. 1. – 14. 2. 2027

**Letní semestr:**
- Výuka: 16. 2. – 15. 5. 2027
- Zkouškové období: 18. 5. – 30. 6. 2027
- Prázdniny: 1. 7. – 31. 8. 2027

**Státní závěrečné zkoušky (SZZ):** termíny červen 2027 a září 2027.

Přesný rozvrh konkrétního předmětu najdete v STAGu.`,
    sources: [
      {
        title: 'Akademický kalendář — FAI UTB',
        url: 'https://fai.utb.cz/studium/akademicky-kalendar/',
      },
      {
        title: 'IS/STAG — portál studenta',
        url: 'https://portal.utb.cz/',
      },
    ],
  },
  {
    keywords: [
      'studijni oddeleni',
      'kontakt',
      'referentka',
      'uredni hodiny',
      'kde je',
      'sekretariat',
    ],
    answer: `**Studijní oddělení FAI:**

- **Budova:** U51, 1. patro, místnost 127
- **Adresa:** Nad Stráněmi 4511, 760 05 Zlín
- **Telefon:** +420 57 603 5003
- **E-mail:** studijni@fai.utb.cz

**Úřední hodiny:**
- Pondělí – čtvrtek: 9:00–11:00 a 12:30–14:30
- Pátek: pouze na základě předchozí domluvy

Pro rychlou komunikaci doporučujeme e-mail nebo osobní návštěvu v úředních hodinách.`,
    sources: [
      {
        title: 'Studijní oddělení — FAI UTB',
        url: 'https://fai.utb.cz/fakulta/studijni-oddeleni/',
      },
    ],
  },
  {
    keywords: [
      'program',
      'obor',
      'co studovat',
      'bakalarske',
      'magisterske',
      'doktorske',
      'zamereni',
    ],
    answer: `**Studijní programy FAI UTB:**

**Bakalářské studium (3 roky):**
- Informační a řídicí technologie
- Softwarové inženýrství
- Bezpečnostní technologie, systémy a management
- Inteligentní systémy s roboty

**Navazující magisterské studium (2 roky):**
- Informační technologie
- Inženýrská informatika
- Bezpečnostní technologie, systémy a management
- Učitelství informatiky pro ZŠ a SŠ

**Doktorské studium (4 roky):**
- Inženýrská informatika
- Bezpečnostní technologie

Všechny programy jsou akreditovány a některé lze studovat prezenčně i kombinovaně.`,
    sources: [
      {
        title: 'Studijní programy — FAI UTB',
        url: 'https://fai.utb.cz/studium/studijni-programy/',
      },
    ],
  },
  {
    keywords: [
      'erasmus',
      'zahranici',
      'vymena',
      'staz',
      'stipendium',
      'vyjet ven',
      'international',
    ],
    answer: `**Zahraniční mobility — Erasmus+ a další programy:**

- **Erasmus+ studijní pobyt:** 3–12 měsíců na partnerské univerzitě v EU i mimo ni
- **Erasmus+ praktická stáž:** 2–12 měsíců ve firmě v zahraničí
- **Stipendium:** cca 550–750 € / měsíc (podle cílové země)
- **Kdo se může přihlásit:** studenti po ukončeném 1. ročníku Bc. studia s průměrem do 2,5

**Jak na to:**
1. Výběrové řízení probíhá 2× ročně (únor, září)
2. Zvolíte partnerskou univerzitu (FAI má ~30 partnerů)
3. Přihláška + motivační dopis + jazykový certifikát

Kontakt: koordinátor zahraničních mobilit FAI — erasmus@fai.utb.cz`,
    sources: [
      {
        title: 'Zahraniční mobility — FAI UTB',
        url: 'https://fai.utb.cz/mezinarodni-vztahy/',
      },
      {
        title: 'Erasmus+ na UTB',
        url: 'https://www.utb.cz/zahranicni-vztahy/',
      },
    ],
  },
]

export const fallbackResponse: DemoResponse = {
  keywords: [],
  answer: `Přímou odpověď jsem nenašel, ale nejbližší související zdroje jsou níže.

Toto je **demo verze** chatbota s omezenou znalostní bází.`,
  sources: [
    {
      title: 'Studijní oddělení FAI',
      url: 'https://fai.utb.cz/studium/studijni-oddeleni/',
    },
    {
      title: 'Přijímací řízení — FAI UTB',
      url: 'https://fai.utb.cz/studium/prijimaci-rizeni/',
    },
    {
      title: 'Harmonogram akademického roku',
      url: 'https://fai.utb.cz/studium/harmonogram/',
    },
  ],
  rephrasings: [
    'Jaké jsou podmínky přijímacího řízení na FAI?',
    'Kde najdu úřední hodiny studijního oddělení?',
    'Jaké studijní programy FAI nabízí?',
  ],
}

function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export function matchDemoResponse(query: string): DemoResponse {
  const normalized = normalizeText(query)
  let bestMatch: DemoResponse | null = null
  let bestScore = 0

  for (const response of demoResponses) {
    let score = 0
    for (const keyword of response.keywords) {
      if (normalized.includes(keyword)) {
        score += keyword.length
      }
    }
    if (score > bestScore) {
      bestScore = score
      bestMatch = response
    }
  }

  return bestMatch ?? fallbackResponse
}
