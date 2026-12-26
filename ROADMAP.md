# Plan rozwoju Zipybets

Celem jest sprawdzalna jakość prognoz meczowych oraz przejrzysty widok na telefonie. Rożne i żółte kartki mają pierwszeństwo, gole i wyniki uzupełniają analizę.

## Stan obecny

- Tendencje porównują kluby na tle ligi w bieżącym sezonie, z liczebnościami i bez traktowania braków jako zera.

- Przegląd kolejki pozwala porównać szanse jednego progu w przyszłych zaplanowanych meczach.

- Porównanie przed i po meczu korzysta z pierwszej zapisanej prognozy po skonfigurowaniu trwałego magazynu. Otwarcie ligi obejmuje też mecze z najbliższych 72 godzin w innych kolejkach. Niezależny zapis wszystkich 8 lig ma kontrolę kompletności danych i gotowy harmonogram opt-in ([instrukcja](ARCHIVE.md)). Audyt 26 XII: nadal zero nowych rekordów E1/E0. Następny krok: zatwierdzić świeży, dozwolony prywatny pakiet i skonfigurować sekrety Actions; dopiero potem podgląd, zapis i pomiar rzeczywistego pokrycia.

- Karta zaplanowanego meczu pokazuje wskazany dokładny wynik i jego prawdopodobieństwo. Szczegóły obejmują prognozy, statystyki historyczne i H2H.
- Gole korzystają z adaptacji Dixon–Colesa, z formą i strzałami celnymi, gdy są dostępne. Dla kartek używany jest rozkład Poissona, a dla rożnych także rozkład ujemny dwumianowy przy nadmiernej zmienności. W szczegółach obu statystyk można wybrać próg liczby zdarzeń.
- Porównanie 246 meczów Premier League wykazało zmianę częstości wskazania 1:1 z 189 do 47. Ten pomiar opisuje różnorodność wskazań. Wyniki obecnego modelu na dwóch sezonach opisuje [walidacja](VALIDATION.md).

## 1. Przegląd danych i pomiar jakości

- [x] Sprawdź, w których badanych ligach i sezonach dostępne są kompletne gole, rożne, kartki i strzały celne. Zmierz też udział spotkań, dla których można wyświetlić prognozę.
- [x] Zweryfikuj dopasowanie klubów z obu źródeł oraz zachowanie po przełożeniu meczu, przy nowej drużynie i po awarii pobierania danych.
- [x] Przygotuj powtarzalne porównanie chronologiczne. Dla każdego meczu używaj tylko wcześniejszych danych. Zestaw obecny model z podstawą ligową na wspólnej próbie.
- [x] Zapisz wyniki osobno dla rożnych, kartek i goli. Dla liczby zdarzeń raportuj błąd oczekiwanej liczby oraz jakość rozkładu; dla wyniku domu, remisu i wyjazdu użyj log loss lub Brier score i sprawdź kalibrację. Raport z walidacji pozostaje narzędziem deweloperskim.

## 2. Ulepszanie modelu na podstawie pomiarów

- [x] Porównaj Poissona i rozkład ujemny dwumianowy na wspólnej próbie rożnych i kartek. Wdrożono drugi rozkład dla rożnych przy zaobserwowanej nadmiernej zmienności.
- [x] Zmierz pokrycie typowych zakresów rożnych i kartek, również według przedziałów podawanego prawdopodobieństwa.
- [x] Sprawdź kalibrację skrajnych wartości oraz rozstrzygnięć meczu w przedziałach prawdopodobieństwa.
- [ ] Przetestuj wpływ formy, wagi starszych meczów i sposobu przybliżania estymat drużyny do średniej ligowej w małych próbach.
- [ ] Dla goli porównaj Dixon–Colesa z prostszą bazą ligową oraz zmierz osobno wpływ strzałów celnych i dostępność tej statystyki.
- [ ] Zmieniaj model produkcyjny po weryfikacji na okresie testowym oddzielonym od okresu doboru parametrów. Przy rozbieżnych wynikach między ligami udokumentuj kompromis.

## 3. Interfejs i stabilność

- [x] Pokaż w Kontekście, czym wyróżniają się drużyny na tle ligi, gdy liczebność na to pozwala.

- [x] Przejrzyj kartę meczu i wykresy na wąskim ekranie oraz w jasnym i ciemnym motywie. Ułatw odczyt najważniejszych prawdopodobieństw z poziomu pierwszego widoku.
- [x] Pokaż typowe zakresy w szczegółach prognozy oraz liczebność próby, okres danych i średnią ligową przy rożnych i kartkach.
- [ ] Ujednolić komunikaty o brakujących danych i czytelnie oznaczać zaobserwowane wartości w historii.
- [x] Utrwal test startu aplikacji i test widoku bez klucza API. Po zmianach wdrożeniowych sprawdź wersję uruchomioną w Streamlit, gdy można otworzyć panel.
