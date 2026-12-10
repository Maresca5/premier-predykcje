# Walidacja prognoz

## Próba i odtworzenie

Dane pochodzą z archiwum Football-Data dla Premier League, La Liga, Bundesligi, Serie A i Ligue 1. Sezon 2023/24 dostarcza historii początkowej. Sezon 2024/25 służy do porównania rozkładów, a 2025/26 do sprawdzenia wyniku na późniejszym okresie. W każdym sezonie oceniono 1752 zakończone spotkania. Prognozy goli udało się policzyć dla odpowiednio 1725 i 1726 spotkań (98,5%). Ocenę każdej pary modeli wykonano na tych samych meczach z dostępną statystyką.

Kompletność par pól dla rożnych, żółtych kartek i strzałów celnych wyniosła 100% we wszystkich badanych wycinkach poza Bundesligą 2024/25, gdzie każda z tych statystyk miała pokrycie 99,7%. Gole były kompletne w oczyszczonych zbiorach meczów.

Dla każdego spotkania wykorzystano dane z poprzedniego sezonu i wcześniejszych dni bieżącego sezonu. Liga jest punktem odniesienia obliczonym z ważonych średnich goli i zdarzeń. Porównanie goli używa tej samej korekty Dixon–Colesa zarówno dla średniej ligowej, jak i dla prognozy pary. Aplikacja domyślnie może używać dłuższej historii, więc raport opisuje tę konkretną konfigurację pomiaru.

Aby powtórzyć analizę, pobierz pliki z [archiwum Football-Data](https://www.football-data.co.uk/data.php) i zapisz je np. jako `2324-E0.csv`, `2425-E0.csv`, `2526-E0.csv`, analogicznie dla SP1, D1, I1 i F1. Uruchom:

```sh
python validate_forecasts.py /ścieżka/do/csv 2023 2024 2025 --output wyniki.csv
python -m unittest discover -s tests
```

## Wnioski

| Sezon | Zdarzenie | Błąd liczby zdarzeń MAE, model / liga | Log loss, model / liga | Log loss, kandydat ujemny dwumianowy |
|---|---|---:|---:|---:|
| 2024/25 | Rożne | 2,724 / 2,720 | 2,639 / 2,635 | **2,630** |
| 2025/26 | Rożne | 2,739 / 2,721 | 2,645 / 2,640 | **2,636** |
| 2024/25 | Żółte kartki | 1,689 / 1,690 | 2,157 / 2,160 | 2,152 |
| 2025/26 | Żółte kartki | 1,606 / 1,609 | 2,098 / 2,098 | 2,097 |
| 2024/25 | Gole | 1,457 / 1,332 | 1,083 / 1,088 | — |
| 2025/26 | Gole | 1,491 / 1,317 | 1,112 / 1,081 | — |

Dla goli log loss dotyczy rozstrzygnięcia meczu, a MAE dotyczy sumy bramek. Średnie prawdopodobieństwo remisu wyniosło 25,7% i 26,1% wobec zaobserwowanych 25,1% i 25,6%. To kontrola średniej kalibracji dla remisu. Wyniki Brier dla modelu / ligi wyniosły 0,645 / 0,660 i 0,661 / 0,654. Potrzeba jeszcze kalibracji w zakresach prawdopodobieństwa i pomiaru wpływu formy i strzałów celnych.

Dla rożnych rozkład ujemny dwumianowy ma niewielką przewagę log loss w obu sezonach. Wykres meczu używa go, gdy wariancja historyczna liczby rożnych przekracza średnią. Średnia oczekiwana pozostaje tą samą liczbą, więc zmiana rozkładu nie zmienia MAE. Dla kartek różnica w późniejszym sezonie jest marginalna, więc w widoku pozostaje Poisson.

## Typowe zakresy rożnych i żółtych kartek

Granice odpowiadają 15. i 85. percentylowi rozkładu liczby zdarzeń. Obie granice są włączone do przedziału. Ponieważ liczba zdarzeń jest całkowita, wyświetlane prawdopodobieństwo to pełna masa przedziału, zwykle większa niż 70%. Ocena obejmuje tylko spotkania, w których dostępne były zarówno prognoza, jak i rzeczywista liczba zdarzeń.

| Sezon | Zdarzenie | Mecze | Średnie prawdopodobieństwo modelu | Rzeczywiste pokrycie |
|---|---|---:|---:|---:|
| 2024/25 | Rożne | 1724 | 76,4% | 75,3% |
| 2025/26 | Rożne | 1726 | 76,4% | 75,3% |
| 2024/25 | Żółte kartki | 1724 | 79,7% | 77,6% |
| 2025/26 | Żółte kartki | 1726 | 80,0% | 78,7% |

Skrypt wypisuje również pokrycie w grupach co 5 punktów procentowych. W sezonie 2025/26 zakresy kartek z podawanym prawdopodobieństwem 70–75% objęły wynik w 66,5% z 275 meczów. Dla przedziałów rożnych ocenianych na 80–85% pokrycie wyniosło 72,4% na 87 meczach. W widoku procent przedstawia prawdopodobieństwo modelu. Po tym pomiarze nie dopasowywano współczynnika korekty.

## Łączenie terminarza i wyników

Dla sezonu 2025/26 porównano sumę zbiorów gospodarzy i gości z każdego pliku `terminarz_*_2025.csv` z nazwami w sezonowym CSV pobranym przez `load_results`. Wywołanie `match_name([nazwa], roster)` dla każdej nazwy dało wzajemnie jednoznaczne pokrycie obu list. Premier League, La Liga i Serie A miały po 20 klubów, Bundesliga i Ligue 1 po 18. Kontrola obejmuje nazwy z zapisanych terminarzy. Bieżąca odpowiedź football-data.org wymaga klucza API.

Testy w `tests/test_app.py` odtwarzają zmianę terminu dla tego samego identyfikatora, brak daty, zgodne i sprzeczne aliasy oraz debiut drużyny bez historii. Nowy klub pojawia się w terminarzu, a brak próby domowej lub wyjazdowej pozostawia prognozę pustą. Przy awarii CSV zakończony mecz z API może uzupełnić gole. Brakujące rożne i kartki pozostają nieznane. Przy braku terminarza i dostępnych wynikach aplikacja udostępnia ręczny wybór pary.

## Kalibracja progów i rozstrzygnięć w sezonie 2025/26

Próbę stanowiły mecze ośmiu lig, z historią od 2024/25. Oceniono wszystkie trzy progi oferowane w widoku każdej statystyki. Tabela pokazuje domyślne progi oraz trzy rozstrzygnięcia. Każda komórka ze skrajnym zakresem podaje średnią prognozę, częstość obserwowaną i liczebność. Kreska oznacza pusty przedział.

| Zdarzenie | Mecze | Model | Obserwacja | Prognozy ≤10% (model / obserwacja, n) | Prognozy >90% (model / obserwacja, n) |
|---|---:|---:|---:|---|---|
| Co najmniej 10 rożnych | 2871 | 50,1% | 50,9% | — | — |
| Co najmniej 4 kartki | 2871 | 54,2% | 54,5% | — | — |
| Wygrana gospodarzy | 2871 | 41,9% | 43,2% | 6,0% / 22,0%, n=191 | 93,7% / 62,5%, n=64 |
| Remis | 2871 | 26,0% | 26,0% | 6,5% / 21,8%, n=133 | — |
| Wygrana gości | 2871 | 32,0% | 30,8% | 5,7% / 14,4%, n=416 | 93,7% / 83,3%, n=12 |

Pełny wydruk walidatora zawiera liczebność, średnią prognozę i obserwację w przedziałach co 10 pkt proc. Małe grupy dają niepewną ocenę. Do odtworzenia pobierz CSV dla sezonów 2425 i 2526. Uruchom poprzednie polecenie z latami 2024 2025 dla pięciu pierwotnych lig, a następnie z opcjami `--league Championship --league Eredivisie --league "Primeira Liga"` dla trzech nowych.

Dla nowych lig przyjęto dotychczasowe wagi czasowe 30 dni dla Championship i 28 dla Eredivisie i Primeira Ligi. Te parametry nie były strojone na sezonie oceny. W CSV z sezonów 2024/25, 2025/26 i części 2026/27 z 10 grudnia wszystkie zakończone mecze miały komplet par pól HC/AC, HY/AY i HST/AST. W bieżącej części sezonu było to odpowiednio 240, 134 i 116 meczów.

## Zapis przedmeczowy i dane darmowe

Domyślnie zapis jest wyłączony. Administrator może ustawić zmienną środowiskową `ZIPYBETS_FORECAST_DB` na bezwzględną ścieżkę pliku SQLite na trwałym, zapisywalnym woluminie z obsługą blokad SQLite. Katalog musi istnieć. To wariant bez opłat za API magazynu, np. na własnym serwerze. Sama lokalna ścieżka na Community Cloud nie zapewnia trwałości. Po restarcie i ponownym wdrożeniu należy potwierdzić odczyt tego samego rzeczywistego zapisu. Dotychczasowa baza predykcje.db nie dostarcza wymaganej historii wersji modelu i chwil publikacji.

Podczas wyświetlenia kolejki aplikacja próbuje utrwalić pierwszą dostępną prognozę każdego zaplanowanego meczu z identyfikatorem dostawcy. Nie wymaga to rozwinięcia karty. Zegar SQLite sprawdza termin przy zapisie. Brak harmonogramu działającego bez odwiedzin; mecze bez zapisu pozostają bez porównania. Czas, wersja, prawdopodobieństwa i oczekiwane liczby dla każdej strony pozostają w pierwszej obserwacji. Przy zmianie obliczeń należy zmienić identyfikator wersji. Nie importujemy rekonstrukcji jako obserwacji.

[OpenFootball](https://github.com/openfootball/football.json/tree/3b8066e9c5825a84536185b8f11482cee3c7cb97/2026-27) udostępnia w domenie publicznej rundy, drużyny, daty i wyniki. Kontrola 10 grudnia 2026: w każdej z ośmiu lig ostatni dostępny wynik końcowy pochodził z 20 września. Późniejsze wpisy terminarza nie uzupełniają wyników. Dane nadają się do walidacji goli; te pliki nie zawierają rożnych, kartek ani strzałów celnych. Nie włączono ich jako źródła bieżących wyników.
[Football-data.org](https://www.football-data.org/coverage) obejmuje wszystkie osiem lig aplikacji w darmowym planie. [Cennik](https://www.football-data.org/pricing) podaje terminarz, tabele, opóźnione wyniki i limit 10 żądań/min. Wykorzystujemy istniejący terminarz i identyfikator spotkania.

### Trwały zapis na Streamlit Community Cloud

Opcjonalną bazę PostgreSQL 12+ można uruchomić np. w darmowym projekcie Neon. Właściciel wybiera dostawcę i region, tworzy bazę oraz rolę z dostępem do niej i możliwością utworzenia tabeli w schemacie public. W ustawieniach aplikacji Community Cloud → Secrets dodaje na najwyższym poziomie TOML:

    ZIPYBETS_FORECAST_DATABASE_URL = "<postgresql URL dostawcy z wymaganym TLS>"

Nie umieszczaj adresu z hasłem w repozytorium. Streamlit udostępnia sekrety najwyższego poziomu jako zmienne środowiskowe. PostgreSQL ma pierwszeństwo przed SQLite; jego awaria wyświetla komunikat i nie przekierowuje zapisów do innego magazynu. Bez obu ustawień funkcja jest wyłączona. Dane SQLite pozostają w swoim pliku; podłączenie PostgreSQL rozpoczyna zapis w wybranej bazie.

Otwórz kolejkę z przyszłym meczem mającym prognozę. W konsoli własnej bazy sprawdź identyfikator i czas zapisu poleceniem `SELECT fixture, saved, kickoff, version FROM public.match_forecast_v1 ORDER BY saved DESC LIMIT 10`. Po restarcie i ponownym wdrożeniu sprawdź, czy ten sam rekord nadal istnieje i zachował czas. Po zakończeniu meczu porównanie odczyta ten rekord. Bez odwiedzin kolejki nie ma gwarancji zapisania prognozy. [Instrukcja Neon dla Streamlit](https://docs.streamlit.io/develop/tutorials/databases/neon).

Adres może być bezpośrednim lub pooled URI Neon. Akceptowany jest też tekst postaci `psql 'postgresql://…'` jako wartość sekretu; aplikacja wyodrębnia URI bez uruchamiania polecenia. Pozostaw oryginalny host i parametry TLS. Limit połączenia wynosi 8 sekund. Limity zapytania (3 s), blokady (1,5 s) i UTC obowiązują w obrębie transakcji. Komunikaty rozróżniają błędny format, nieudane połączenie oraz nieudaną operację po połączeniu. Nie zawierają szczegółów poświadczeń.
