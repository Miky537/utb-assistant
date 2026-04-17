# frontend/

Demo frontend k FAI UTB RAG chatbotu: statická mock verze webu fai.utb.cz
se zasazeným chatbot widgetem v pravém dolním rohu.

## Tech stack

- **React 19** + **TypeScript 5.7** (strict, žádné `any`)
- **Vite 6** — build + dev server
- **Tailwind CSS 4** + **shadcn/ui** — Card, Button, Input, Textarea, ScrollArea, Avatar
- **motion 12** — animace widgetu (bubble pulse, panel expand, typing dots, message entry)
- **jotai** — chat state (`messagesAtom`, `isLoadingAtom`, `sendMessageAction`, `isWidgetOpenAtom`)
- **react-markdown** + **remark-gfm** — rendering odpovědí
- **lucide-react** — ikony

## Quick start

```bash
cd frontend
yarn install --ignore-engines   # --ignore-engines kvůli Node 20.9 vs ESLint 9 peer check
yarn dev                        # http://localhost:5173
```

Build a preview:

```bash
yarn build         # tsc -b && vite build → dist/
yarn preview       # serve dist/
yarn typecheck     # tsc --noEmit
yarn lint          # eslint .
```

## Demo dotazy pro chatbot

Chatbot odpovídá v češtině. Vyzkoušejte:

- **Jaké jsou podmínky přijetí?**
- **Kolik stojí studium?**
- **Kdy začíná zimní semestr?**
- **Kde najdu studijní oddělení?**
- **Jaké programy mohu studovat?**
- **Jak funguje Erasmus?**

Keyword matching v `src/lib/demo-responses.ts` normalizuje diakritiku, takže
"prijeti" / "přijetí" / "prijmacky" mapují na stejnou odpověď.

## Struktura

```
src/
├── main.tsx              # React 19 entry + JotaiProvider
├── App.tsx               # <SitePage /> + <ChatWidget />
├── index.css             # Tailwind import + UTB CSS vars
├── site/
│   └── SitePage.tsx      # mock fai.utb.cz v jednom souboru (header, hero, news, programs, contact, footer)
├── chatbot/              # chatbot widget
│   ├── ChatWidget.tsx    # root: bubble ↔ panel toggle (AnimatePresence)
│   ├── ChatBubble.tsx    # floating bubble s pulse animací
│   ├── ChatPanel.tsx     # rozbalený panel: header, welcome/messages, input
│   ├── MessageList.tsx   # messages + typing + error
│   ├── MessageBubble.tsx # user vs assistant styling, markdown, sources
│   ├── SourceChip.tsx    # klikatelný zdroj
│   ├── TypingIndicator.tsx
│   ├── WelcomeScreen.tsx # 4 suggested queries (shadcn Button outline)
│   ├── ChatInput.tsx     # shadcn Textarea + Button, Enter=send, Shift+Enter=newline
│   └── useAutoScroll.ts  # sticky scroll na nové zprávy
├── ui/                   # shadcn/ui primitivy (copy-paste)
│   ├── button.tsx, card.tsx, input.tsx, textarea.tsx, scroll-area.tsx, avatar.tsx
├── lib/
│   ├── api.ts            # ★ integration seam — jediný swap-point pro backend
│   ├── demo-responses.ts # 6 realistických českých mock odpovědí
│   └── cn.ts             # clsx + twMerge util
├── store/
│   └── chat-atoms.ts     # jotai atomy + actions
└── types/
    ├── api.ts            # ChatRequest, ChatResponse, Source, ChatApi
    ├── chat.ts           # Message, Role, SuggestedQuery
    └── site.ts           # NewsItem, Program, ContactInfo, NavItem
```

## Integration seam — `lib/api.ts`

Jediná hrana mezi UI a „backendem". Aktuálně obsahuje `MockChatApi`, která:

1. Přijme `{ query, history }`
2. Normalizuje query (lowercase + bez diakritiky)
3. Matchne nejlepší `DemoResponse` z `demo-responses.ts`
4. Přidá 800–1500ms umělou delay pro realistický typing feel
5. Vrátí `{ answer, sources }`

**Napojení na reálný backend v budoucnu:** one-line change v `lib/api.ts`:

```ts
// Stávající:
export const api: ChatApi = new MockChatApi()

// Budoucí:
export const api: ChatApi = new HttpChatApi('/api/chat')
```

`HttpChatApi` bude jen `fetch(url, { method: 'POST', body: JSON.stringify(req) })`.
Type kontrakty (`ChatRequest`, `ChatResponse`) v `types/api.ts` jsou pre-shaped
podle `backend/rag_chatbot.py:chat()` signature — stačí, aby backend vystavil
endpoint s JSON tělem `{ query, history }` a vracel `{ answer, sources }`.

## Známé limitace demo verze

- **Mock odpovědi** — 6 předpřipravených témat + fallback. Reálný RAG backend není napojen.
- **Žádná persistence** — chat history zmizí při refresh stránky.
- **Žádné auth** — widget je veřejný, bez loginu.
- **Jen light theme** — žádný dark mode toggle.
- **Node 20.9 + ESLint 9** — `yarn install` potřebuje `--ignore-engines`
  (peer požaduje Node ≥ 20.19). Pro produkci bumpnout Node nebo ESLint.

## Design zásady

- **shadcn-first** — preferuj shadcn komponenty (`Card`, `Button`, `Input`,
  `Textarea`, `ScrollArea`, `Avatar`) před ručním Tailwind stylováním.
- **Striktní typování** — žádné `any`, všechny props jako interface,
  všechny hooks a funkce s explicitními návratovými typy tam, kde to
  není triviálně odvoditelné.
- **Jotai atomický přístup** — read-only komponenty (`MessageList`) sahají
  jen na atom, který potřebují. `sendMessageAction` je write-only action atom.
- **Brand barvy** jako CSS vars v `index.css` — `--color-utb-primary`,
  `--color-utb-accent` atd. Tailwind `@theme` je napojuje pod `bg-utb-primary`,
  `text-utb-accent` apod.

## Další plánované změny (mimo tento PR)

- Backend API wrapper (FastAPI kolem `backend/rag_chatbot.py:chat()`) — samostatný plán.
- Streaming odpovědí, CORS, error handling pro síťové chyby.
- Screencast + screenshot do README.
