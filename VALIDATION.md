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

### Protokół porównania ze starszą aplikacją (11 grudnia 2026)

Okno oceny ustalono przed obliczeniami: 21.09–10.12.2026, po końcu rozpoznawczej próby OpenFootball. Historia rośnie po każdym dniu, do trzech poprzednich sezonów plus bieżący, bez spotkań z dnia prognozy. Porównanie jest rekonstrukcją. Na każdej metryce wszystkie warianty dostają te same mecze. Warianty pojedyncze: czas zaniku 90 dni, regularyzacja 35% dla obu stron gdy mniejsza próba dom/wyjazd ma mniej niż 30 meczów, pominięcie formy W/D/L. Bez wariantu łączonego i bez strojenia na oknie oceny.

Warunek wdrożenia goli: na późniejszej, reprezentatywnej próbie o produkcyjnym pokryciu historii i strzałów, log loss 1X2 mniejszy od obecnego i bazy, bez wzrostu Brier i MAE sumy goli względem obu. Dla rożnych wymagamy poprawy MAE sumy oraz Brier i log loss 10+ względem obecnego i bazowego. Sprawdzamy kierunek per liga oraz zgodność średniej prognozy z częstością zdarzenia. Wynik ograniczony do trzech lig jest diagnostyczny.

**Odtworzenie** (lokalne CSV o nazwach np. `2627-E1.csv`, bez pobierania danych):

```sh
python compare_models.py /sciezka/do/csv --start 2026-09-21 --end 2026-12-10 --league Championship --league Eredivisie --league 'Primeira Liga' --output wyniki.csv
```

Użyto dziewięciu istniejących plików z sezonów 2024/25, 2025/26 i 2026/27 dla E1, N1 i P1. Brakuje sezonu 2023/24, który aplikacja również uwzględnia, gdy jest dostępny. Nie pobierano nowych CSV. Komplet obu kolumn strzałów celnych w historii wyniósł 2818/2818. Dla pięciu pozostałych lig brakuje lokalnych CSV za oceniany okres. W sprawdzonym repozytorium OpenFootball ostatnim dostępnym stanem był wcześniej opisany commit 3b8066e, bez późniejszych wyników. Poprzednie analizy korzystały z tych sezonów do opisu danych i walidacji innych cech; okres jest rozłączny z próbą 395 meczów. Nie jest to prospektywny test oryginalnych zapisów.

**Wyniki**. W plikach pierwszy oceniony mecz przypadał 9 października, ostatni 9 grudnia 2026. Pokrycie goli i rożnych 270/270 lokalnych zakończonych spotkań w oknie. MAE dotyczy sumy obu stron. Brier dla goli to suma trzech kwadratów błędów 1X2; dla rożnych to błąd binarny zdarzenia 10+. Dwie ostatnie kolumny podają średnią prognozę i częstość obserwowaną dla faworyta 1X2 (najwyższe z trzech prawdopodobieństw, w tym remis) albo dla 10+ rożnych. P oznacza Poissona, NB ujemny dwumianowy z produkcyjnym powrotem do Poissona przy braku nadmiernej dyspersji. Stara metoda określa wyłącznie średnią sumy; P i NB są tu wspólnymi rozkładami porównawczymi.

**Łącznie**

| Metryka | Wariant | n | MAE | Brier | Log loss | Prognoza | Obserwacja |
|---|---|---:|---:|---:|---:|---:|---:|
| corners | current_NB | 270 | 2.8055 | 0.2531 | 0.6997 | 0.5386 | 0.5593 |
| corners | current_P | 270 | 2.8055 | 0.2535 | 0.7006 | 0.5447 | 0.5593 |
| corners | league_NB | 270 | 2.7837 | 0.2499 | 0.6930 | 0.5397 | 0.5593 |
| corners | league_P | 270 | 2.7837 | 0.2499 | 0.6931 | 0.5460 | 0.5593 |
| corners | legacy_NB | 270 | 2.9420 | 0.2691 | 0.7377 | 0.5327 | 0.5593 |
| corners | legacy_P | 270 | 2.9420 | 0.2709 | 0.7428 | 0.5385 | 0.5593 |
| goals | current | 270 | 1.5794 | 0.6410 | 1.0769 | 0.5700 | 0.4778 |
| goals | league | 270 | 1.4281 | 0.6566 | 1.0834 | 0.4171 | 0.3889 |
| goals | no_form | 270 | 1.5618 | 0.6395 | 1.0718 | 0.5567 | 0.4778 |
| goals | shrink35 | 270 | 1.5494 | 0.6339 | 1.0577 | 0.5511 | 0.4704 |
| goals | tau90 | 270 | 1.5467 | 0.6349 | 1.0597 | 0.5505 | 0.4704 |

**Championship**

| Metryka | Wariant | n | MAE | Brier | Log loss | Prognoza | Obserwacja |
|---|---|---:|---:|---:|---:|---:|---:|
| corners | current_NB | 145 | 3.0124 | 0.2455 | 0.6844 | 0.5753 | 0.5931 |
| corners | current_P | 145 | 3.0124 | 0.2458 | 0.6852 | 0.5839 | 0.5931 |
| corners | league_NB | 145 | 3.0091 | 0.2441 | 0.6814 | 0.5746 | 0.5931 |
| corners | league_P | 145 | 3.0091 | 0.2440 | 0.6812 | 0.5832 | 0.5931 |
| corners | legacy_NB | 145 | 3.0969 | 0.2545 | 0.7071 | 0.5742 | 0.5931 |
| corners | legacy_P | 145 | 3.0969 | 0.2558 | 0.7111 | 0.5824 | 0.5931 |
| goals | current | 145 | 1.4366 | 0.6571 | 1.1020 | 0.5513 | 0.4483 |
| goals | league | 145 | 1.3379 | 0.6500 | 1.0744 | 0.4383 | 0.4414 |
| goals | no_form | 145 | 1.4190 | 0.6562 | 1.0979 | 0.5400 | 0.4552 |
| goals | shrink35 | 145 | 1.4110 | 0.6485 | 1.0766 | 0.5316 | 0.4345 |
| goals | tau90 | 145 | 1.4341 | 0.6539 | 1.0867 | 0.5298 | 0.4483 |

**Eredivisie**

| Metryka | Wariant | n | MAE | Brier | Log loss | Prognoza | Obserwacja |
|---|---|---:|---:|---:|---:|---:|---:|
| corners | current_NB | 71 | 2.6206 | 0.2611 | 0.7157 | 0.5435 | 0.5070 |
| corners | current_P | 71 | 2.6206 | 0.2618 | 0.7171 | 0.5475 | 0.5070 |
| corners | league_NB | 71 | 2.5314 | 0.2517 | 0.6967 | 0.5444 | 0.5070 |
| corners | league_P | 71 | 2.5314 | 0.2520 | 0.6973 | 0.5484 | 0.5070 |
| corners | legacy_NB | 71 | 2.8130 | 0.2858 | 0.7723 | 0.5412 | 0.5070 |
| corners | legacy_P | 71 | 2.8130 | 0.2876 | 0.7767 | 0.5452 | 0.5070 |
| goals | current | 71 | 1.9792 | 0.6611 | 1.1075 | 0.6123 | 0.4648 |
| goals | league | 71 | 1.6902 | 0.6728 | 1.1058 | 0.4024 | 0.2535 |
| goals | no_form | 71 | 1.9531 | 0.6552 | 1.0958 | 0.5961 | 0.4648 |
| goals | shrink35 | 71 | 1.9229 | 0.6515 | 1.0864 | 0.5900 | 0.4648 |
| goals | tau90 | 71 | 1.8676 | 0.6505 | 1.0916 | 0.5887 | 0.4789 |

**Primeira Liga**

| Metryka | Wariant | n | MAE | Brier | Log loss | Prognoza | Obserwacja |
|---|---|---:|---:|---:|---:|---:|---:|
| corners | current_NB | 54 | 2.4933 | 0.2632 | 0.7197 | 0.4333 | 0.5370 |
| corners | current_P | 54 | 2.4933 | 0.2634 | 0.7201 | 0.4358 | 0.5370 |
| corners | league_NB | 54 | 2.5103 | 0.2629 | 0.7194 | 0.4400 | 0.5370 |
| corners | league_P | 54 | 2.5103 | 0.2630 | 0.7195 | 0.4430 | 0.5370 |
| corners | legacy_NB | 54 | 2.6957 | 0.2862 | 0.7743 | 0.4103 | 0.5370 |
| corners | legacy_P | 54 | 2.6957 | 0.2896 | 0.7832 | 0.4119 | 0.5370 |
| goals | current | 54 | 1.4373 | 0.5713 | 0.9691 | 0.5650 | 0.5741 |
| goals | league | 54 | 1.3255 | 0.6533 | 1.0778 | 0.3795 | 0.4259 |
| goals | no_form | 54 | 1.4304 | 0.5739 | 0.9702 | 0.5498 | 0.5556 |
| goals | shrink35 | 54 | 1.4297 | 0.5713 | 0.9689 | 0.5524 | 0.5741 |
| goals | tau90 | 54 | 1.4269 | 0.5633 | 0.9454 | 0.5558 | 0.5185 |

Dla rożnych obecny model ma MAE gospodarzy/gości 2.457/2.064, baza ligowa 2.498/2.110. Dla starego wariantu podział na strony nie istnieje. Wyniki według ligi i przedziały kalibracji drukuje CLI. Żaden wariant nie spełnił warunku wdrożenia.

### Pilotaż xG Premier League

Źródło: © 11footy, [wydanie 11footy-2026-11-10](https://github.com/fm-devlab/11footy-dataset/releases/tag/11footy-2026-11-10), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Zipybets agreguje strzały i udostępnia niekomercyjny przykład. Pobierz tylko plik ligi i użyj zatwierdzonych lokalnych CSV 2425-E0 i 2526-E0:

```sh
curl -fL https://github.com/fm-devlab/11footy-dataset/releases/download/11footy-2026-11-10/england.premier-league.csv.zip -o /tmp/pl-xg.zip
python build_xg_pilot.py /tmp/pl-xg.zip /sciezka/do/csv xg_example.json
```

Importer sprawdza SHA-256. Sumuje wyłącznie unikalne śledzone strzały z kompletnym xG i sprawdza ich liczbę z sumą strzałów drużyny w warstwie feed. Brak śledzonych strzałów, również przy potencjalnym zerze, wyłącza stronę. Spośród 9600 rozegranych meczów 3874 spełniały warunki dla obu stron. Ostatni kompletny: 31.10.2026, ostatni rozegrany w zbiorze: 08.11.2026. Połączenie z CSV wymaga dokładnej daty i uporządkowanej pary po jawnych aliasach; niejednoznaczne klucze są pomijane.

Ocena retrospektywna 2025/26 z rozgrzewką 2024/25. Obie strony mają strzały celne w 760/760 wierszy CSV. Przed każdą datą bierzemy ostatnie do pięciu meczów w odpowiedniej roli z 120 dni, minimum trzy i komplet xG we wszystkich. Dla gospodarzy średnia z xG zdobytych u siebie i oddanych przez gości na wyjazdach, symetrycznie dla gości. Stałe 80% obecnego modelu goli z dostępną historią + 20% sygnału xG, bez strojenia. Ta sama macierz wyników. Późniejsze korekty źródła są możliwe; nie mamy dat historycznej publikacji strzałów ani pełnej trzysezonowej rozgrzewki.

| 15.08.2025–24.05.2026, wspólne 158/380 meczów | Log loss 1X2 | Brier 1X2 | MAE sumy goli |
|---|---:|---:|---:|
| Odtworzony model | 1,1376 | 0,6817 | 1,4353 |
| Wariant xG | 1,1045 | 0,6654 | 1,3863 |

222 mecze poza próbą. To pomiar na dostępnej podpróbie, bez niezależnego potwierdzenia poprawy. Panel pokazuje jeden zamrożony przykład (ostatni kwalifikujący się mecz w porządku data, gospodarz, gość). Archiwum źródłowe nie trafia do repozytorium. Aplikacja czyta wyłącznie mały lokalny wynik importu, bez dostępu sieciowego do 11footy. Wycofanie pilota: revert commitu wdrożenia.
