# Die kleinere Schrittweite nach der Kontaktbildung hilft

Auf 40 neuen Graphen mit je sieben getrennten Entwicklungsverläufen
löst die vorab gewählte Regel **235 von 280 Durchgängen** vollständig.
Mit unveränderter Rate gelingen 204. Bei beiden Schätzungen
profitieren die Netze von der Halbierung der Rate nach den ersten
16 Aktualisierungen. Ein eigenständiger Vorteil des Zeitpunkts
erreicht die [vorab gesetzte Hürde](local-timing-protocol.md) nicht.

## Vollständig gelöste Durchgänge

Jede Spalte enthält 40 Versuche. Die Zahlen in den Spaltenköpfen
sind die Häufigkeiten beider Kanäle in Sechzehnteln. Ein
vollständiger Durchgang verlangt die richtige Antwort in allen
3.072 Kombinationen von Aktivität und Hintergrund. Die letzte
Spalte zählt die Graphen, die das bei allen sieben Verteilungen
schaffen. Die sieben Versuche beginnen jeweils von derselben
anfänglichen Struktur, mit getrennter Lernhistorie.

| Schätzung und Rate ab Update 17 | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 | Summe | Alle sieben |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vorher, 0,10 | 26 | 33 | 33 | 32 | 27 | 26 | 27 | 204 | 4 |
| **Vorher, 0,05** | 33 | 37 | 34 | 36 | 33 | 30 | 32 | **235** | 15 |
| Aktuell, 0,10 | 31 | 35 | 32 | 29 | 25 | 27 | 26 | 205 | 3 |
| Aktuell, 0,05 | 38 | 39 | 38 | 37 | 37 | 35 | 32 | 256 | 23 |
| Hauptregel ohne neue E-Kontakte | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Hauptregel ohne neue I-Kontakte | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Die Auswahl auf 15941 bis 15950 gibt der vorherigen Schätzung
mit Rate 0,05 den Vorrang. Auf den unabhängigen Startwerten 15951
bis 15990 gewinnt sie 49 Durchgänge, verliert 18 und verbessert
die Bilanz von 22 Graphen. Das Hauptkriterium ist erfüllt.
Die temporäre Sperre der neuen erregenden oder der neuen
hemmenden Verbindungen hebt die vollständige Funktion auf.
Die 64 vorgeschalteten Zellen besitzen ihre Polarität schon
zu Beginn. Die Empfänger starten ohne Kontakte. Die Verbindungen
und ihre Beträge entstehen durch lokale Aktivität, den festen
Aktivitätssollwert 0,5 und den Vergleich mit zwei Kanälen.

Bei aktueller Schätzung gewinnt die kleinere Rate 56 Durchgänge
und verliert fünf, auf 32 Graphen verbessert sich die Bilanz.
Bei gleicher späterer Rate 0,05 bringt der Wechsel von der
vorherigen zur aktuellen Schätzung 39 Gewinne und 18 Verluste.
Nur 19 der 40 Graphen haben eine positive Bilanz. Damit fehlt
ein Graph zur vorab festgelegten Grenze. Die 256 vollständigen
Durchgänge sind ein Anlass für eine unabhängige Wiederholung.
Bei Rate 0,10 ist die Differenz nur ein Durchgang.

## Was wird geschätzt?

Wie im [Versuch mit mehreren Vorgängern](local-lags.md)
erfolgt eine Aktualisierung nach jeweils 16 angenommenen Paaren.
Die lokale mittlere Antwort und zwei regularisierte Steigungen
liefern die Korrektur. Das bisherige Verfahren schätzt sie
aus dem vorangegangenen Fenster. Die Vergleichsbedingung
behält während des Lernens 32 Messungen des aktuellen Fensters,
bis die Statistiken vorliegen. Beim Betrieb sind diese Messungen
entfernt. Weder die Auswahl der Reize noch die Auswertung
nach dem Lernen haben sich geändert. Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/2299edd/docs/local-timing.md)
gibt eine Stabilitätsgrenze für einen einzelnen konstanten
linearen Modus. Aus den hier beobachteten Unterschieden folgt
keine globale Kontraktion des Netzes.

## Reproduktion

~~~sh
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/timing.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/timing.py /tmp/new-timing --run
~~~

Die [Auswertung](local-circuit/timing.py) prüft Impulse, Paarungen,
Gewichte der Rezeptorzuflüsse, die Kontaktwahl bis einschließlich
Fenster 16 bei gleicher Zeitlage, die beiden Eingriffe und jedes
Prüfraster. In der Spalte `rate` steht die anfängliche Rate,
der Teiler ab Update 17 steht hinter dem Bindestrich im Feld `arm`.
Die [Auswahl](local-circuit/timing-development) benötigte 89,83 s
und 12.776 KiB maximalen RSS, die
[Bestätigung](local-circuit/timing-confirmation) 193,37 s und
32.728 KiB. Der frühere Durchlauf `lags all4-16` wurde nach
der Umstellung zusätzlich gegen sein Archiv geprüft.

Der [Anschlussversuch mit 80 Graphen](local-recruitment.md)
ersetzt erregende und hemmende Partner getrennt vor dem Lernen.
