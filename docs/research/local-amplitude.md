# Lokale Schaltungen bei schwankender Reizstärke

Je nach Reizverteilung lösen **37 bis 40 der 40 Graphen** die
Trennaufgabe bei allen 1.024 Reizkombinationen. Die ursprüngliche
statische Übertragung erreicht höchstens eine vollständige Lösung.
Die Zellen haben während der Entwicklung weder eine Zielantwort
noch einen externen Fehler erhalten. Die zwei Eingangskanäle,
das Fenster für gemeinsame Wechsel und der Arbeitspunkt der
Rezeptoren sind vorgegeben.

## Wo die Wirkung entsteht

Wir verwenden die [beidseitige Regel](local-window.md) bei denselben
vier Reizverteilungen. Das neue [Protokoll](local-amplitude-protocol.md)
verlangt korrekte Antworten bei zwei unabhängig veränderlichen
Amplituden von 70 bis 130 Prozent in Schritten von zwei Prozentpunkten
sowie bei Ruhe. Eine Ausgabe über 0,5 muss genau bei einem aktiven
Rezeptor auftreten. Bei zwei oder keinem aktiven Rezeptor muss sie
unter 0,5 liegen.

Jeder innere Kontakt sieht nach dem weichen Routing den Strom
F(u) = u / (1 + exp(u/2 − 2)). Beim Reiz von Stärke eins hat ein
Rezeptor die Aktivität vier. Sein anschließender Kontakt trägt das
halbe Gewicht, denn F(4) = 2. Die Eingangsströme in die inneren Zellen
stimmen beim Lernen mit der Referenz überein. Im Inneren bleiben
die ReLU-Antworten unter 2,8. Dort steigt F noch streng. Nach
[Lean](https://github.com/SirGator/NERVA_Math/blob/a9c8625/docs/drive-range.md)
liegt die Übertragung am Rezeptor im gesamten Prüfintervall bei
90 bis 100 Prozent des Nennwerts. Bei den gegebenen Vorzeichen und
Aktivitäten können erregende Pfade allein die benötigte Umkehrung
zwischen Einzel- und Doppelreiz nicht erzeugen.

## Vollständige Lösungen auf den Graphen 15591 bis 15630

| Aktivierung je Kanal | Statisch | Konstante Hälfte | Weich | Antrieb nachträglich gesenkt | Zufallsquellen | Rohaktivität im Lernsignal |
|---|---:|---:|---:|---:|---:|---:|
| 25 / 25 % | 0 | 0 | **37** | 4 | 11 | 35 |
| 50 / 50 % | 1 | 2 | **40** | 5 | 26 | 39 |
| 75 / 75 % | 1 | 0 | **38** | 3 | 14 | 38 |
| 25 / 75 % | 0 | 0 | **38** | 2 | 17 | 37 |

Jede Verteilung verwendet dieselben 40 Graphen. Durch die nachträgliche
Senkung des Antriebs mit passender Anpassung der ersten Gewichte
bleiben die Antworten bei Nennreiz bis auf Rundung erhalten. Alle
entstandenen Synapsen sind identisch. Nur noch zwei bis fünf Graphen
beantworten alle Fälle korrekt. Damit trägt der Arbeitspunkt im
Betrieb entscheidend zur Robustheit bei.

Zufällige Quellen mit gleicher Polarität und Entstehungszeit kosten
mindestens 14 vollständige Lösungen. Die Übertragung in der **Lernregel**
selbst bringt gegenüber der Verwendung der unmodulierten inneren
Aktivitäten höchstens zwei zusätzliche Lösungen. Der vorab verlangte
Gewinn von acht wird hier verfehlt.

## Antworten und aktive Kontakte bei weicher Übertragung

| Verteilung | Ruhe | A | B | A und B | Median des kleinsten Abstands | Schlechtester Abstand | E / I pro Netz |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25 / 25 % | 100 % | 100 % | 100 % | 97,32 % | 0,297 | −0,385 | 9,63 / 6,38 |
| 50 / 50 % | 100 % | 100 % | 100 % | 100 % | 0,330 | 0,013 | 9,63 / 6,38 |
| 75 / 75 % | 100 % | 100 % | 100 % | 99,98 % | 0,305 | −0,040 | 9,58 / 6,43 |
| 25 / 75 % | 100 % | 100 % | 100 % | 99,05 % | 0,304 | −0,154 | 9,85 / 6,15 |

Der vorzeichenbehaftete Abstand ist positiv bei richtiger
Entscheidung. Alle Fehler liegen bei Doppelreizen. Wenn die
erregenden Kontakte ausfallen, fehlen alle positiven Antworten.
Wenn die hemmenden Kontakte ausfallen, überschreiten alle
Doppelantworten die Schwelle. Keine Sperre lässt eine vollständige
Lösung übrig. Nach Wiederherstellung stimmen alle Ergebnisse exakt
überein. E und I zählen Kontakte mit positivem Betrag.

Die Robustheit beruht auf einer Kombination aus lokalem Wachstum
und einer passenden Eingangsdynamik. Die Anwesenheit beider Zelltypen
und die Wahl der Eingangsempfindlichkeit sind Versuchsbedingungen.
Die Aufgabe umfasst zwei unabhängige binäre Reize während der
Entwicklung. Eine Übertragung auf Sprachdaten und spikende
Wahrnehmung muss separat geprüft werden.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/run.py amplitude /tmp/nerva-amplitude
python3 -B docs/research/local-circuit/amplitude.py /tmp/nerva-amplitude
~~~

Ohne Pfad rekonstruiert der zweite Befehl aus den
[Kontaktlisten](local-circuit/amplitude.tsv) mit NumPy die
1.474.560 Einzelentscheidungen, alle Stimuluszahlen und die
Kontrollgraphen. Der CPU-Lauf dauerte 85,28 s bei maximal
12.896 KiB RSS. Der [frühere Versuch](local-window.md) erzeugte
mit dem gemeinsam genutzten Code eine bytegleiche Ergebnistabelle.
