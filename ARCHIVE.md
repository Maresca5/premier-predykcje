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

Prywatny pakiet jednej ligi zawiera cztery CSV z wynikami i statystykami z
uprawnionego źródła: `2026.csv`, `2025.csv`, `2024.csv`, `2023.csv` (lata
przykładowe), w schemacie aplikacji. Bieżący sezon musi odpowiadać wszystkim
zakończonym spotkaniom, także z ostatniej kolejki; brak rożnych, żółtych kartek
lub strzałów celnych blokuje zapis. Starsze sezony wymagają niezależnie
potwierdzonych liczebności. Dane nie mogą być przechowywane w publicznym Git.

`fixtures.json` zawiera rzeczywistą odpowiedź terminarza football-data.org
z zachowanymi ID, ligą, sezonem i rzeczywistym czasem pobrania:

```json
{"source":"football-data.org","league":"E0","season":2026,"fetched_at":"2026-12-26T06:00:00Z","matches":[]}
```

Tablica `matches` powinna obejmować wszystkie spotkania bieżącego sezonu.
`coverage.json` to **niezależna kontrola** kompletności i terminów: lista
wszystkich zakończonych spotkań w sezonie i potwierdzonych przyszłych w
oknie, po zweryfikowaniu crosswalku do ID football-data.org. Nie kopiuj
automatycznie listy z `fixtures.json` – nie byłaby niezależną kontrolą.
Przykład schematu (oznaczenia i liczby przykładowe, NIE pakiet do uruchomienia):

```json
{"league":"E0","season":2026,"checked_at":"2026-12-26T06:00:00Z","window_end":"2026-12-30T06:00:00Z","complete_window":true,"reference":"Nazwa i wersja niezależnego dozwolonego źródła","historical_counts":{"2025":380,"2024":380,"2023":380},"finished":[{"id":123,"kickoff":"2026-12-20T15:00:00Z"}],"upcoming":[{"id":456,"kickoff":"2026-12-27T15:00:00Z"}]}
```

Podaj prawdziwe ID i godziny. Manifest musi być sprawdzony maks. 24 h temu,
obejmować aktualne następne 72 h, mieć jawne potwierdzenie pełnego okna i
liczebności poprzednich sezonów. Pusty zakres to sukces wyłącznie po takim
sprawdzeniu. Porównujemy zakończone mecze z ORYGINALNYM CSV (przed uzupełnieniem
samych goli przez API), identyfikatory i godziny z manifestem, integralność
każdego rynku, a także poprawność już istniejącego zapisu. Brak lub niespójność
wejść zatrzymuje zapis dla danej ligi; nie podstawiamy zer ani nie nadpisujemy
prognoz. Wszystkie wymagane prognozy w lidze są obliczane przed pierwszym zapisem.

```sh
python archive_forecasts.py --league E0 --season 2026 --input /path/to/private-bundle/E0
python archive_forecasts.py --all --season 2026 --input /path/to/private-bundle --write
```

Podgląd nie łączy się z magazynem. Zapis wymaga `ZIPYBETS_FORECAST_DATABASE_URL`
lub bezwzględnej prywatnej ścieżki `ZIPYBETS_FORECAST_DB`. Tryb `--all` przetwarza
osiem katalogów (E0, E1, SP1, I1, D1, F1, N1, P1) niezależnie i zwraca raport
JSON dla każdej ligi. Kod 1: niepełna prognoza lub zapis, kod 2: błąd danych lub
magazynu, kod 0: wszystkie ligi sprawdzone, także jawnie zweryfikowane puste okna.

## GitHub Actions — konfiguracja po zapewnieniu wejść

Workflow `archive-forecasts.yml` ma harmonogram 06:17 i 14:17 UTC oraz ręczny
podgląd. Nie uruchamia się cyklicznie ani nie zapisuje bez jawnego ustawienia
repozytoryjnej zmiennej `ZIPYBETS_ARCHIVE_ENABLED=true`. Wymaga dwóch prywatnych
sekretów Actions:

- `ZIPYBETS_ARCHIVE_BUNDLE_URL`: bezpośredni adres HTTPS do świeżego, prywatnego
  ZIP z ośmioma katalogami i wyłącznie plikami opisanymi wyżej; bez przekierowań.
- `ZIPYBETS_FORECAST_DATABASE_URL`: adres istniejącego magazynu Neon, ustawiony
  wyłącznie przez właściciela w Secrets. Nie umieszczaj go w rozmowach, Git ani
  publicznych logach. Sekret Streamlit nie jest automatycznie sekretem GitHuba.

ZIP jest sprawdzany pod kątem rozmiaru, dokładnej listy ścieżek i duplikatów.
Nie publikujemy plików wejściowych ani szczegółów połączenia. Usuń pakiet po
zakończeniu zadania. Najpierw wykonaj ręczny podgląd wszystkich lig i sprawdź
raport. Następnie włącz zmienną, wykonaj ręczny zapis przed kickoffem i
potwierdź w Neon dokładne ID, godzinę, saved < kickoff oraz wersję modelu.
Dopiero po tym uznaj harmonogram za potwierdzony. Aby wyłączyć, usuń zmienną.

**Stan na 26 XII 2026:** dostawca świeżego kompletnego, dozwolonego pakietu nie
jest jeszcze zatwierdzony; harmonogram pozostaje wyłączony. Nie tworzymy
automatycznego pobierania CSV bezpośrednio z football-data.co.uk (jego
[zasady użycia](https://football-data.co.uk/contact.php) ograniczają automatyczne
pobieranie i zakres użycia). Football-data.org dostarcza terminarz i wyniki, nie
pełne darmowe statystyki. Sam dostęp do klucza API lub świeży terminarz nie
rozwiązuje braku danych. Nie uruchamiaj produkcyjnego zapisu na zastępczych,
niekompletnych albo niezweryfikowanych danych.
