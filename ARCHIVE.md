# Zapisy prognoz

Odczyt po meczu jest po identyfikatorze i tej samej godzinie rozpoczęcia. Zapis
po starcie jest blokowany zegarem magazynu. Nigdy nie uzupełniamy starych
meczów odtworzoną prognozą. Pierwszy zapis nie jest nadpisywany; po zmianie
godziny starego zapisu nie przypisujemy do nowej godziny.

Normalne otwarcie ligi zapisuje wybraną kolejkę oraz mecze z potwierdzoną
godziną na kolejne 72 h z już wczytanego terminarza tej ligi. Nie trzeba
otwierać prognozy danego meczu ani wybierać każdej kolejki. Nie wywołuje to
dodatkowych zapytań do dostawców danych. Samo działanie strony nie oznacza,
że ligi, których nikt nie otworzył, są pokryte.

## Niezależny proces (bez otwierania strony)

Przygotuj prywatny katalog jednej ligi. Umieść w nim cztery CSV z danymi
dopuszczonymi do takiego użycia, np. `2026.csv`, `2025.csv`, `2024.csv`,
`2023.csv` z kolumnami używanymi przez aplikację. Dodaj `fixtures.json`:

```json
{"source":"football-data.org","league":"D1","season":2026,"fetched_at":"2026-12-21T07:00:00Z","matches":[]}
```

Wstaw aktualny czas pobrania i prawdziwą tablicę `matches` z odpowiedzi v4
dla tej ligi i sezonu, a nie pustą tablicę z przykładu. Nie przenoś klucza
API ani innych sekretów do tego pliku. Terminarz starszy niż 24 godziny jest
odrzucany. Dostawca nie publikuje chwil dostępności poszczególnych wierszy CSV:
operacyjnie używaj tylko aktualnych, kompletnych pakietów przedmeczowych.
Nie dodawaj pakietów danych ani sekretów do Git.

```sh
python archive_forecasts.py --league D1 --season 2026 --input /path/to/private-bundle
python archive_forecasts.py --league D1 --season 2026 --input /path/to/private-bundle --write
```

Pierwsze wywołanie nie łączy się z magazynem. Drugie używa
`ZIPYBETS_FORECAST_DATABASE_URL` z otoczenia albo bezwzględnej prywatnej ścieżki
`ZIPYBETS_FORECAST_DB` (np. do testowego SQLite). Proces nie pobiera danych
z sieci. Osobno raportuje liczbę kwalifikujących się meczów, szans 1X2 oraz
potwierdzonych zapisów. Brak pełnego pokrycia w trybie zapisu zwraca kod 1,
błąd wejść lub magazynu kod 2. Uruchomienie dla wielu lig wymaga osobnego
pakietu dla każdej ligi.

Harmonogram produkcyjny nie jest włączony. Włącz go dopiero po zapewnieniu
regularnych, dozwolonych źródeł kompletu danych, autoryzacji magazynu w danym
środowisku i potwierdzeniu pierwszego rzeczywistego zapisu sprzed kickoffu.
