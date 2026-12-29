# Die Zahl der Paare erklärt fast den ganzen beobachteten Gewinn

Bei den drei extremen Eingabeverteilungen lösen die Netze mit
allen passenden Vorgängern **88 von 120 Durchgängen** vollständig.
Wiederholen wir für dieselben Änderungszeitpunkte nur den jüngsten
passenden Vorgänger, gelingen 86. Der vorab geforderte Abstand von
15 wird verfehlt. Diese kleine Differenz belegt keine Gleichwertigkeit
der beiden Regeln.

## Ergebnis

Die [festgelegte Auswahl](local-lags-protocol.md) auf zehn Graphen
15891 bis 15900 wählt vier mögliche Vorgänger und 16 Paare pro
Gewichtsänderung. Bei den 40 neuen Graphen 15901 bis 15940 bedeutet
eine vollständige Lösung, dass alle 3.072 Hintergrund- und
Amplitudenfälle die jeweils verlangte Antwort erhalten. Die Zahlen
oben in den Spalten sind Einschalthäufigkeiten der beiden Kanäle
in Sechzehnteln. Jeder Graph durchläuft alle sieben Verteilungen.

| Entwicklung | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Alle passenden der letzten vier | 31 | 29 | 32 | 33 | 29 | 28 | 31 |
| Jüngster so oft wie passende Vorgänger | 31 | 28 | 32 | 33 | 30 | 29 | 27 |
| Nur der jüngste passende | 34 | 24 | 35 | 35 | 31 | 25 | 27 |
| Direkter Vorgänger, acht Paare pro Änderung | 35 | 37 | 27 | 34 | 21 | 27 | 16 |
| Alle, neue Erregung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Alle, neue Hemmung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Die Hauptvariante erreicht zwischen 28 und 33 vollständige
Lösungen. Für 30 in jeder Spalte fehlen in drei Verteilungen
ein oder zwei Graphen. Auch der verlangte Zuwachs von vier
Lösungen gegenüber dem jüngsten passenden Vorgänger gelingt nur
in einer der drei extremen Verteilungen. Beide Polaritäten tragen
in der fertigen Schaltung zur Funktion bei. Die Erregung und
Hemmung der Ausgangspopulation waren vor der Entwicklung vorgegeben.
Die Kontakte zum Empfänger sind während der Entwicklung entstanden.

## Was die Lernregel tatsächlich ändert

Bei allen passenden Vorgängern liegt die Masse der Paare zwischen
Einzelreizen in den sieben Verteilungen bei 49,61 bis 50,33 %.
Das erfüllt das Intervall 47 bis 53 % aus der
[Rechnung für unabhängige Reize](https://github.com/SirGator/NERVA_Math/blob/d06b693/docs/local-eligibility.md).
Bei einmaliger Wahl des jüngsten Vorgängers reicht der Anteil
von 41,30 bis 59,25 %. Die Zahl der Gewichtsänderungen steigt
in den drei extremen Verteilungen von im Mittel rund 42 auf 55.
Die Wiederholungskontrolle reproduziert die Änderungszeitpunkte
und Anteile der Hauptvariante exakt. Sie verwendet denselben
aktuellen Reiz in jedem Vergleich und tauscht nur den früheren
Messwert aus. Zusätzliche Paare sind voneinander abhängig.

Die [Auswertung](local-circuit/lags.py) bestätigt die Paarzahlen
anhand zweier separater Quellen, der vorangegangenen lokalen
Aktivitätsgrenzen und der tatsächlichen Reizfolgen. Es fehlen
keine Paare und es kommen keine hinzu. Die
[Lernspur](../../examples/local_circuit/eligibility.rs)
wird nur zur Entwicklung verwendet. Die vorherige Bestätigung
zur [Frist](local-eligibility.md) ist bytegleich reproduziert.

~~~sh
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/lags.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/lags.py /tmp/new-lags --run
~~~

Die Simulationen für [Auswahl](local-circuit/lags-development)
und [Bestätigung](local-circuit/lags-confirmation) benötigten
104,14 bzw. 194,78 s mit 12.992 bzw. 32.748 KiB maximalem RSS.

Die [Folgeprüfung zur Zeitlage und Lernrate](local-timing.md)
behält dieselben Paarungen und trennt die Antwortschätzung von
der Stärke der späteren Korrektur.
