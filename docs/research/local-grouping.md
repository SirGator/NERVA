# Die Zahl der Vergleiche je Gewichtsänderung ist entscheidend

Mit bis zu 16 früheren Beobachtungen steigt die Zahl vollständig
gelöster Verläufe von **549 auf 661 von 700**, wenn die Zelle
jeweils 64 statt 16 Paare für die lokale Schätzung nutzt. Alle
vier langen Varianten sehen genau dieselben 10.674.011 Paare.
Der bisherige kurze Bereich erreicht bei 2.802.991 Paaren 658
Lösungen. Für einen Vorteil des längeren Bereichs reichen die drei
zusätzlichen Lösungen [nach dem Protokoll](local-grouping-protocol.md)
nicht aus.

## Kontrollierter Test nach der Partnerwahl

Jeder der 100 Graphen durchläuft die sieben Eingabeverteilungen
getrennt. Die Spaltenwerte bezeichnen Einschalthäufigkeiten in
Sechzehnteln. Die ersten 16 Gewichtsänderungen und alle 16 gebildeten
Kontakte stimmen einschließlich ihrer Geburtszeiten zwischen den
Varianten überein. Ab dann variieren wir Vergleichsbereich, Zahl
der Paare je Fenster und Lernrate. Auch die beiden Rezeptoren
entwickeln sich in allen fünf Bedingungen identisch.
Nur 3.072 von 3.072 richtigen Antworten zählen als Lösung.
Maßgeblich ist die [gemeinsame Mittelung](local-consolidation.md)
am Ende der Entwicklung.

| Plan | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 | Summe | Alle sieben | Vor Mittelung |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kurz, 4 Vorgänger, 16 Paare, Rate 0,05 | 100 | 99 | 100 | 100 | 90 | 85 | 84 | 658 | 74 | 641 |
| Lang, 16 Vorgänger, 16 Paare, 0,05 | 85 | 77 | 80 | 88 | 64 | 82 | 73 | 549 | 28 | 472 |
| Klein, 16 Vorgänger, 16 Paare, 0,0125 | 98 | 92 | 96 | 97 | 38 | 40 | 33 | 494 | 19 | 493 |
| Mittel, 16 Vorgänger, 32 Paare, 0,025 | 100 | 97 | 100 | 99 | 79 | 71 | 65 | 611 | 50 | 605 |
| Breit, 16 Vorgänger, 64 Paare, 0,05 | 100 | 99 | 100 | 100 | 90 | 87 | 85 | **661** | 76 | 654 |

Breit gewinnt gegenüber lang auf 60 Graphen und verliert auf
sechs. Gegenüber klein liegt der Saldo bei +167 auf 77 positiven
Graphen, vor der Mittelung bei +161. So werden beide Erholungskriterien
erfüllt. Die nominelle Rate pro gezähltem Paar ist für klein,
mittel und breit identisch. Mehr Beobachtungen vor einer Änderung
wirken sich auch auf die Schätzung der lokalen Steigungen, die
Zahl der Eingriffe und die zeitliche Reichweite der Mittelung aus.
Dieser Vergleich trennt diese Beiträge noch nicht.

Gegenüber kurz gewinnt breit in den drei seltenen Bedingungen
neun Verläufe und verliert sechs, mit einem positiven Saldo auf
sieben Graphen. Auch in den übrigen vier Bedingungen bleibt wenig
Spielraum. Die getrennte akute Sperre aller neuen E- oder aller
neuen I-Kontakte in der breiten Variante lässt jeweils keinen
vollständig gelösten Durchgang übrig.

## Präzision der unabhängigen Prüfung

Auf Graph 16351 in der langen Variante ergab die unabhängige
Rechnung beim Doppelreiz (0,72 und 0,86) zuerst einen Treffer zu
viel bei allen drei Hintergründen. Das Python-Skript bildete
Gewicht × (Übertragungsfaktor × Aktivität). Die Laufzeit berechnet
(Gewicht × Übertragungsfaktor) × Aktivität. Bei FP32 ergaben sich
0,49999997 und 0,50000024 auf verschiedenen Seiten der Schwelle
0,5. Der [Prüfer](local-circuit/amplitude.py) rechnet nun in derselben
Reihenfolge. Alle Zählungen stimmen ohne Toleranz überein. Die
gemessenen Antworten und die strikte Schwelle blieben unverändert.

## Reproduktion

~~~sh
cargo test --release --locked --features development --example local_circuit
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/grouping.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/grouping.py --run NEU --jobs 5
~~~

Die fünf [Messungen](local-circuit/grouping/) liefen parallel.
In Tabellenreihenfolge benötigten die Prozesse 128,32, 130,90,
131,16, 130,61 und 159,64 s bei je 15.428 KiB maximalem RSS.
Breit enthält zusätzlich beide Sperrkontrollen.
