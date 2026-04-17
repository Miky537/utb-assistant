#!/usr/bin/env python3
"""Test the calendar event parser on actual calendar PDF text."""
import sys, os, io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Test 1: Parser functions directly
from backend.ingest.text_utils import (
    _is_calendar_pdf, _parse_czech_date, _format_czech_date,
    _classify_calendar_event, _parse_calendar_events,
    _calendar_event_to_sentence,
)
import datetime

print("=== Test _is_calendar_pdf ===")
assert _is_calendar_pdf("Časový plán výuky a akcí spojených s výukou na FAI UTB ve Zlíně pro akademický rok 2025/2026")
assert not _is_calendar_pdf("Studijní plán bakalářského studia")
print("  PASS")

print("\n=== Test _parse_czech_date ===")
d = _parse_czech_date("12. 9. 2025")
assert d == datetime.date(2025, 9, 12), f"got {d}"
d = _parse_czech_date("1. 1. 2026")
assert d == datetime.date(2026, 1, 1), f"got {d}"
d = _parse_czech_date("no date here")
assert d is None
print("  PASS")

print("\n=== Test _format_czech_date ===")
s = _format_czech_date(datetime.date(2025, 9, 12))
assert s == "12. září 2025", f"got {s!r}"
s = _format_czech_date(datetime.date(2026, 1, 1))
assert s == "1. ledna 2026", f"got {s!r}"
print("  PASS")

print("\n=== Test _classify_calendar_event ===")
assert _classify_calendar_event("Výuka (rozvrhované aktivity)") == 'teaching'
assert _classify_calendar_event("Zkouškové období (5 týdnů)") == 'exam_period'
assert _classify_calendar_event("Opravné zkouškové období") == 'retake_exam'
assert _classify_calendar_event("Vánoční prázdniny") == 'holidays'
assert _classify_calendar_event("Kroužkový a doplňující předzápis") == 'enrollment'
assert _classify_calendar_event("Imatrikulace studentů") == 'matriculation'
assert _classify_calendar_event("Promoce absolventů") == 'graduation'
assert _classify_calendar_event("(státní svátek) sudé úterý") == 'no_classes'
assert _classify_calendar_event("Kontrola studia po 1. semestru") == 'study_check'
assert _classify_calendar_event("Zimní semestr") == 'semester'
assert _classify_calendar_event("Letní semestr") == 'semester'
print("  PASS")

print("\n=== Test _parse_calendar_events on real data ===")
# This is actual text from mdocs_33449.pdf pages 1-3
raw_text = """Článek 1 Úvodní ustanovení Ustanovení tohoto rozhodnutí děkana upřesňuje časový plán výuky v akademickém roce (dále jen AR ) 2025/2026 dle Studijního a zkušebního řádu Univerzity Tomáše Bati ve Zlíně (dále jen UTB ) ve studijních programech bakalářského a magisterského studia na Fakultě aplikované informatiky (dále jen FAI ) a navazuje na Rozhodnutí rektora č. 2/2025 - Rámcový časový plán výuky na UTB ve Zlíně pro akademický rok 2025/2026. Článek 2 Časový plán výuky pro AR 2025/2026 30. 8. 2025 Mezní termín zápočtů a zkoušek v AR 2024/2025. od 1. 9. 2025 Zápisy pro AR 2025/2026. 1. 9. 2025 - 31. 1. 2026 Zimní semestr 29. 8. 2025 - 7. 9. 2025 Kroužkový a doplňující předběžný zápis (dále jen předzápis ) na rozvrhové akce pro zimní semestr (dále jen ZS ) AR 2025/2026 (pro studenty kombinované formy studia). (od 7:00 hod. do 24:00 hod) ZS AR 2025/2026. Září 2025 Imatrikulace studentů 1. ročníku bakalářského studia. 12. 9. 2025 - 20. 12. 2025 Výuka (rozvrhované a nerozvrhované aktivity - 14 týdnů). Poznámka: první týden výuky je sudý počínaje 15. 9. 2025 (38. týden). Zahájení výuky kombinované formy studia bude upřesněno v rozvrzích pro jednotlivé ročníky. 14. 12. 2025 - 31. 1. 2026 Hodnocení kvality výuky za ZS AR 2025/2026. 22. 12. 2025 - 1. 1. 2026 Vánoční prázdniny. 2. 1. 2026 - 5. 2. 2026 Zkouškové období (5 týdnů).
--- PAGE 2 ---
Vnitřní normy Univerzity Tomáše Bati ve Zlíně _______________________________________________________________________________________ 6. 2. 2026 - 20. 2. 2026 Opravné zkouškové období (2 týdny). 23. 2. 2026 Kontrola studia po 1. semestru. 6. 2. 2026 - 31. 8. 2026 Letní semestr 16. 1. 2026 - 25. 1. 2026 Kroužkový a doplňující předzápis pro letní semestr (dále jen LS ) AR 2025/2026 (pro studenty kombinované formy studia). 16. 1. 2026 - 19. 1. 2026 Kroužkový předzápis pro LS AR 2025/2026 (pro studenty prezenční formy (od 9:00 hod. do 21:00 hod.) studia). 23. 1. 2026 - 25. 1. 2026 Předzápis na sportovní aktivity a doplňující předzápis na rozvrhové akce pro (od 7:00 hod. do 24:00 hod.) LS akademický rok 2025/2026. 6. 2. 2026 - 15. 5. 2026 Výuka (rozvrhované a nerozvrhované aktivity - 14 týdnů). 2026 - 1. 5. 2026 Výuka v závěrečných ročnících bakalářského a magisterského studia (12 týdnů). 2. 5. 2026 - 30. 5. 2026 Zkouškové období 3. ročníku bakalářského studia (4 týdny). 2. 5. 2026 - 23. 5. 2026 Zkouškové období 2. ročníku magisterského studia (3 týdny). 20. 7. 2026 - 9. 8. 2026 Letní prázdniny. 30. 8. 2026 Mezní termín zápočtů a zkoušek v akademickém roce 2025/2026. 1. 9. 2026 Zahájení akademického roku 2026/2027. do konce září 2026 Kontrola studia po akademickém roce 2025/2026. 23. 5. 2026 Mezní termín ukončení zápočtů a zkoušek 2. ročníku magisterského studia. 30. 5. 2026 Mezní termín ukončení zápočtů a zkoušek 3. ročníku bakalářského studia. 6. 7. 2026 Promoce absolventů bakalářských studijních programů. 7. 7. 2026 Promoce absolventů magisterských studijních programů. RD/0x/25 Časový plán výuky a akcí spojených s výukou na FAI pro akademický rok 2025/2026 str. 2
--- PAGE 3 ---
Vnitřní normy Univerzity Tomáše Bati ve Zlíně _______________________________________________________________________________________ Výuka odpadá: 28. 10. 2025 (státní svátek) sudé úterý 17. 11. 2025 (státní svátek) liché pondělí 3. 4. 2026 (Velký pátek) sudý pátek 6. 4. 2026 (Velikonoční pondělí) liché pondělí 23. 4. 2026 (Rektorský den sportu) lichý čtvrtek 1. 5. 2026 (státní svátek) sudý pátek 8. 5. 2026 (státní svátek) lichý pátek Článek 3 Závěrečné ustanovení Výše uvedený časový plán výuky byl projednán na zasedání Akademického senátu FAI dne XX. XX 2025."""

events = _parse_calendar_events(raw_text, '2025/2026')
print(f"  Parsed {len(events)} events\n")

for i, e in enumerate(events):
    print(f"  [{i+1:2}] type={e['event_type']:15} sem={e['semester']:7} "
          f"start={e['date_start']:10} end={e['date_end']:10}")
    print(f"       {e['text'][:120]}")
    print()

# Verify key events are present
types = [e['event_type'] for e in events]
assert 'teaching' in types, "Missing teaching events"
assert 'exam_period' in types, "Missing exam period events"
assert 'holidays' in types, "Missing holidays events"
assert 'no_classes' in types, "Missing no-class events"
assert 'enrollment' in types, "Missing enrollment events"
assert 'graduation' in types, "Missing graduation events"

# Verify semester tracking
winter_events = [e for e in events if e['semester'] == 'winter']
summer_events = [e for e in events if e['semester'] == 'summer']
print(f"  Winter events: {len(winter_events)}")
print(f"  Summer events: {len(summer_events)}")
assert len(winter_events) > 0, "No winter events"
assert len(summer_events) > 0, "No summer events"

# Verify date normalization
teaching = next(e for e in events if e['event_type'] == 'teaching' and e['semester'] == 'winter')
assert teaching['date_start'] == '2025-09-12', f"Wrong teaching start: {teaching['date_start']}"
assert teaching['date_end'] == '2025-12-20', f"Wrong teaching end: {teaching['date_end']}"
print(f"\n  Winter teaching: {teaching['date_start']} to {teaching['date_end']}")

# Verify NL sentence quality
print(f"\n  NL sentence: {teaching['text']}")
assert 'září' in teaching['text'], "NL sentence should use Czech month names"
assert '2025/2026' in teaching['text'], "NL sentence should include academic year"

print("\n✅ All calendar parser tests passed!")
