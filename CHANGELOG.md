# Historia zmian

## 2026-12-26 — Bezpieczny niezależny zapis ośmiu lig

- Weryfikacja niezależnej listy meczów i godzin, pełnego okresu 72 h oraz pokrycia zakończonych meczów przed połączeniem danych. Niekompletne statystyki blokują zapis; brak odtworzonych prognoz po meczu.
- Tryb wsadowy ośmiu lig, jawne potwierdzenie pustego okna, walidacja wszystkich rynków i raport o brakach.
- Opcjonalny harmonogram GitHub Actions z domyślnie wyłączonymi zapisami, wymaga prywatnego, dozwolonego pakietu danych i skonfigurowanego magazynu.
- Model i interfejs bez zmian. Brak uruchomienia produkcyjnego, dopóki nie zweryfikujemy zasilania danymi.

Wpisy opisują zmiany w kodzie i dokumentacji na podstawie historii Git. Daty odpowiadają datom commitów.

## 2026-12-21

- Przy otwarciu ligi prognozy zapisują się także dla potwierdzonych meczów z najbliższych 72 godzin poza wybraną kolejką, bez dodatkowych pobrań i zmian modelu.
- Porównanie po meczu wymaga tej samej godziny rozpoczęcia co zapis przedmeczowy; sam odczyt nie tworzy tabeli.
- Dodano niezależny proces zapisu z prywatnego pakietu danych. Harmonogram pozostaje wyłączony do czasu potwierdzenia źródła i pokrycia. Zobacz [instrukcję](ARCHIVE.md).

## 2026-12-15

- Obie drużyny strzelą: szansa na karcie, w prognozie i przeglądzie kolejki. W prognozie osobno pokazano częstość w lidze przed meczem. Bez zmian modelu.

- Przegląd kolejki: zapis Over jak w Tendencjach, małe herby i sortowanie od największej szansy, bez zmian prognoz.

- Zakładka Tendencje: porównanie częstości goli, rożnych i żółtych kartek, tło ligi i pełne liczebności po rozwinięciu. Bez nowych źródeł i bez zmian modelu.

- Dodano zwijany terminarz Dziś i jutro, pobierany jednym żądaniem i tylko po kliknięciu.
- Widok mobilny: dokładny wynik prognozy zajmuje mniej miejsca niż szanse 1X2; wynik zakończonego meczu bez zmian.
- Najwyżej jedna różnica historyczna na klub po sprawdzeniu liczebności, porównaniu z resztą ligi oraz korekcie pięciu porównań.
- Bez zmian w obliczaniu prognoz, zapisie prognoz i źródłach danych. Aby wycofać te zmiany, wystarczy odwrócić wspólny commit z terminarzem i zmianami widoku.
- Historia i Statystyki meczu to jedna zakładka: porównanie drużyn i ostatnie mecze na wierzchu, a rozkłady i średnie ważone w rozwijanych sekcjach. Po meczu rzeczywiste statystyki pojawiają się na górze.
- W kafelkach wyróżniono próg Over, a procent przeniesiono niżej. Suwaki i wynik pod nimi stosują ten sam zapis progu.
- W Prognozach kafelki pokazują szanse na Over 2,5 gola, 9,5 rożnego i 3,5 żółtej kartki. Średnie i podział na drużyny pozostają pod suwakiem. Bez zmian w modelu.

## 2026-12-14
- W Kontekście meczu pojawiają się maksymalnie dwa wyróżniki historyczne na tle ligi, z liczebnością próby. Bez zmian w modelu.
- Wariant karty zaplanowanego meczu inspirowany MagicPath: czytelniejsze procenty 1X2, spokojny akcent wyróżniający lidera i osobny, kompaktowy blok dokładnego wyniku. Kursy, pasek szczegółów i obliczenia bez zmian.

## 2026-12-11
- Ostatnie mecze można filtrować według miejsca rozegrania w Drużynach i w statystykach spotkania.
- Na karcie przyszłego meczu wyróżniono szanse 1X2 i umieszczono dokładny wynik niżej. Pasek prowadzi bezpośrednio do prognoz zdarzeń.
- W Historii spotkania jeden selektor przełącza rozkłady, a tabela porównuje procenty obu ekip z osobnymi liczebnościami.
- W Drużynach usunięto pusty nagłówek tabeli i rozdzielono obserwowane częstości od porównania goli z modelem Poissona.
- Uproszczona tabela ligi pokazuje mały herb obok nazwy klubu, gdy dostępny jest jego identyfikator.
- Zapamiętywanie kolejki według ligi i sezonu, niezależne suwaki spotkań, obsługa dat ze strefą oraz ostrożne dopasowanie powtórnych spotkań do CSV.
- Dodano walidator porównujący warianty goli i rożnych na wspólnych meczach oraz wyniki późniejszej próby trzech lig w VALIDATION.md.
- Logo Premier League w nagłówku ma jasne matowe tło w ciemnym motywie.
- Skrócono nawigację, przeniesiono podpis Football-Data.org do stopki i dostosowano tabele kolejki oraz ligi do wąskich ekranów.

## 2026-12-10
- Karta kolejki pokazuje szanse gospodarzy, remisu i gości oraz najczęstszy dokładny wynik z osobnym prawdopodobieństwem. Kursy mają wspólny odczyt i przycisk odświeżania dla ligi, a porównanie modelu z rynkiem ma neutralne kolory.
- Zmieniono konfigurację transakcji PostgreSQL pod kątem połączeń pooled Neon i rozróżniono błędy magazynu.
- Dodano opcjonalny trwały zapis prognoz w PostgreSQL dla Streamlit Community Cloud.

- Opcjonalny zapis pierwszej prognozy na trwałym woluminie SQLite umożliwia porównanie z wynikiem po meczu. Karta odróżnia wynik orientacyjny, szczegóły pokazują próbę, a porównanie kursów pomija EV.

- Nad meczami z jednego dnia pojawia się polska nazwa dnia tygodnia i data. Dzisiejsze spotkania mają oznaczenie „Dzisiaj” według czasu Warszawy.

- Podpisy Gospodarze, Remis i Goście są widoczne nad kursami. Tekst analizy w Kontekście ma rozmiar tekstu prognozy.

- Kursy zajmują trzy równe pola z delikatnym gradientem; nazwę grupy odczytuje czytnik ekranu.

- Karta nadchodzącego meczu pokazuje dostępne kursy 1X2 z tego samego odczytu co szczegóły. Odświeżono jasny motyw kart.

- Karty i grupowanie dni używają czasu Warszawy. Rozróżniono wynik końcowy, typ modelu i szansę na wygraną. Prognozy zdarzeń poprzedzają kursy.

- Poprawiono logo Eredivisie, dodano progi 9 i 11 rożnych oraz suwak łącznej liczby goli od 1 do 5.

- Uzupełniono nazwy klubów w trzech nowych ligach. Przy nierozpoznanej nazwie aplikacja porównuje zakończone mecze z CSV. Karta zaplanowanego spotkania wskazuje przyczynę braku prognozy.

- Dodano Championship, Eredivisie i Primeira Ligę oraz wybór progu rożnych i kartek w szczegółach meczu. Walidator raportuje częstość osiągnięcia każdego progu i rozstrzygnięć 1/X/2 w przedziałach prawdopodobieństwa.

- Spotkanie bez daty nie przerywa pobierania reszty terminarza. Sprzeczne warianty nazwy na tym samym poziomie dopasowania trafiają do ręcznego sprawdzenia. Wyniki kontroli klubów i sytuacji awaryjnych opisuje [walidacja](VALIDATION.md).

- Usunięto zakresy z głównej karty meczu. Są dostępne przy odpowiednich wykresach w szczegółach prognozy.

- Dodano zakres łącznej liczby goli z modelu Dixon–Colesa. Na głównej karcie ikony oznaczają zakresy rożnych, żółtych kartek i goli.

- Dodano typowe zakresy łącznej liczby rożnych i żółtych kartek na kartach zaplanowanych meczów oraz zmierzono ich pokrycie na historycznych kolejkach.
- Przy rozkładach rożnych i kartek pokazano okres danych, liczebność próby oraz średnią ligową.

- Dopasowano karty, paski dat i elementy analiz do aktywnego motywu Streamlit oraz zwiększono kontrast tekstu pomocniczego i oznaczeń formy.

- Domyślna kolejka wynika z daty najbliższego przyszłego meczu. Archiwalne wpisy z nadal aktywnym statusem nie cofają terminarza.
- Zmieniono nagłówek na Zipybets, uproszczono panel boczny do wyboru ligi i zmniejszono typografię prawdopodobieństw rozstrzygnięcia.

- Zmierzono jakość prognoz w pięciu ligach i dwóch sezonach. Dodano powtarzalną walidację, rozkład o większej zmienności dla rożnych i testy startu Streamlit.
- Zastąpiono tabelę podsumowania prognoz kartami dopasowującymi się do szerokości ekranu. Poprawiono obsługę przełożonych spotkań, brakujących dat oraz wyboru ręcznego przy terminarzu bez numerów kolejek.

- Dodano instrukcje dla Codexa, plan rozwoju i historię zmian. Plan obejmuje przegląd jakości danych, porównanie modeli i dopracowanie interfejsu na telefonie.
- Poprawiono start aplikacji Streamlit po zgłoszeniu błędu importu, przenosząc kod prognoz do `app.py` (`9ffc7ac`).
- Zwiększono czytelność wykresów goli, rożnych i kartek. Poziome słupki pokazują prognozę meczu, znaczniki model ligowy, a nad wykresem znajduje się skrót trzech najbardziej prawdopodobnych wartości (`cd9e695`).
- Przywrócono elementy starszego modelu wyniku w adaptacji Dixon–Colesa. Prognoza wykorzystuje formę, grę u siebie i na wyjeździe oraz dostępne strzały celne (`0135fe9`).
- Dodano prognozę dokładnego wyniku do karty zaplanowanego meczu i wysunięto zakładkę prognoz przed statystyki historyczne (`cada229`).
- Dodano prognozy przedmeczowe rożnych, żółtych kartek i goli, szanse wygranej i remisu, porównanie z modelem ligi oraz ręczny wybór pary przy braku terminarza (`9b87522`).

## Lokalny etap odchudzenia Prognoz

- Gole, rożne i kartki w tej kolejności. Usunięto dodatkowy blok 1X2 przy karcie i powtórzenie dokładnego wyniku w narracji. Wyjaśnienia przeniesiono do Modelu.
- Zachowano dotychczasowe obramowanie lidera i reguły mapowania.

## Przegląd kolejki

- Opcjonalny, domyślnie zwinięty przegląd nad kartami pokazuje jeden wspólny próg goli, rożnych lub kartek dla przyszłych zaplanowanych meczów.
- Prognozy są współdzielone z kartami. Braki pozostają jawne. Przegląd nie odczytuje kursów ani nie zapisuje obserwacji.

## Tło ligowe pod suwakami

- Szansa modelu dla goli, rożnych i żółtych kartek ma obok zaobserwowaną częstość tego samego progu i liczebność próby z bieżącego sezonu.
- Próba nie obejmuje dnia meczu ani spotkań z niepełną statystyką. Model, karta główna i Przegląd kolejki pozostały bez zmian.
