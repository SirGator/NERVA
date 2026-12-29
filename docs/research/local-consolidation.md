# Welche Kontaktstärken am Ende der Entwicklung erhalten bleiben

Eine kurze gemeinsame Mittelung der erregenden und hemmenden
Gewichte erhöht die Zahl vollständig gelöster Durchgänge von
637 auf **668 von 700**. Der Saldo ist auf 25 von 100 neuen
Graphen positiv, auf zwei negativ. Die vorab verlangten 30
Verbesserungen auf Graphebene sind damit verfehlt.

## Vergleich am selben Graphen

Der [Empfänger](local-recruitment.md) soll auf genau einen von
zwei Reizen ansprechen. Die lokalen Lernregeln erhalten weder
Zielantworten noch Rückmeldungen über den Erfolg im Test.
Während der Entwicklung bleibt jeder aktive Kontakt unverändert
von der Auswertung. Nach der 16. Aktualisierung startet ein
zweiter Betrag beim aktuellen Gewicht. Nach jeder weiteren
Aktualisierung übernimmt er den Anteil 1/d der Differenz zum
aktiven Gewicht. Bei der Auswertung setzen wir diese Mittelwerte
einmalig in denselben Graphen ein. Die Rezeptoreinstellungen
bleiben identisch.

Die [Auswahl](local-consolidation-protocol.md) auf 20 Graphen
liefert für d = 1, 2, 4, 8, 16, 32, 64 jeweils 124, 128, 127,
126, 115, 98 und 83 Erfolge bei 140 Durchgängen. Mit d = 64
gelingen in den drei seltensten Bedingungen zusammen nur drei
von 60 Verläufen. Wir prüfen d = 2 auf 100 weiteren Graphen.

| Gewichte | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 | Summe | Alle sieben |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Letzter Stand | 97 | 97 | 98 | 93 | 81 | 89 | 82 | 637 | 58 |
| Nur E gemittelt | 99 | 100 | 100 | 100 | 86 | 92 | 90 | 667 | 79 |
| Nur I gemittelt | 98 | 99 | 99 | 97 | 82 | 90 | 88 | 653 | 67 |
| **Beide gemittelt** | 100 | 100 | 100 | 100 | 87 | 92 | 89 | **668** | 80 |
| Danach E gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Danach I gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Jede Spalte bezeichnet die Einschalthäufigkeiten der beiden
Kanäle in Sechzehnteln. Jede Lösung erfordert alle 3.072 richtigen
Antworten nach eigenständiger Entwicklung. Die gemeinsame Variante
gewinnt 34 Durchgänge und verliert drei. Die strengere Zielmarke
von 665 insgesamt und 90 je Spalte scheitert an 1/1 und 1/15.
Der Gewinn durch die E-Mittelung allein beträgt 30, durch I allein
16. Die Wechselwirkung von −15 zeigt Überschneidung auf dieser
Erfolgsskala. Eine entbehrliche Hemmung folgt daraus keineswegs.
Ihre akute Sperre verursacht 2.018.100 falsche Doppelantworten.

## Was bleibt falsch?

Beim letzten Stand treten 10.347 Fehler auf Doppelreize auf,
nach gemeinsamer Mittelung keiner. Bei Einzelreizen sind es
vorher 237 und 323, danach 211 und 361. Alle 32 unvollständigen
Verläufe scheitern schon im Raster ohne Hintergrund. Hier liegen
369 der 572 Fehler, weitere 113 und 90 bei den beiden anderen
Hintergründen. Für die drei seltenen Bedingungen finden wir bei
Fehlschlag im Mittel 53,38 Lernfenster und bei Erfolg 55,01.
In allen 700 Verläufen war der letzte Kontakt nach Fenster 16
gebildet. Diese Beobachtung motiviert einen getrennten Versuch
mit mehr lokalen Vergleichen nach der Partnerwahl.

## Nachvollziehen

~~~sh
cargo test --release --locked --features development --example local_circuit
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/consolidation.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/consolidation.py --run AUSWAHL
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/consolidation.py --selection AUSWAHL --run PRUEFUNG
~~~

Die [Messungen](local-circuit/consolidation/) enthalten die
Kontaktlisten, Stärken und Ergebnisse je Hintergrund. Die Prüfung
rekonstruiert die Lernzeitpunkte aus den Reizen, die Anpassung
der Rezeptoren und alle Rasterantworten aus den fertigen Gewichten.
Die laufende Mittelung benötigt bei zwei Varianten zwei Felder mit
je 64 FP64-Werten im Versuchsprogramm. Zur Inferenz bleiben die
16 Kontakte. Die Simulationen benötigten 39,76 und 184,06 Sekunden
bei 13.072 und 35.492 KiB maximalem RSS.

Der [Folgeversuch](local-practice.md) hält die Partner fest und
verändert die Zahl der zugelassenen früheren Beobachtungen.
