# Die Wahl beider Quellen hilft bei seltenen Signalwechseln

Ein anfangs unverbundener Empfänger lernt, auf genau einen von
zwei Reizen zu reagieren. Aktiviert man beide zusammen oder keinen,
soll seine Antwort unterhalb der Entscheidungsschwelle bleiben.
Auf 80 neuen Ausgangsgraphen mit je sieben getrennten Lernverläufen
löst die lokale Regel **508 von 560 Durchgängen** vollständig.
Werden die Quellen bei gleichen Vorzeichen und Geburtszeiten
zufällig gewählt, gelingen 172. Der Saldo ist auf allen 80 Graphen
positiv. Die [vorab gewählten Bedingungen](local-recruitment-protocol.md)
für die Gesamtleistung und beide Quellenwahlen sind erfüllt.

## Was muss der Empfänger dafür wissen?

* Der Empfänger bekommt keine richtigen Antworten. Er schätzt aus
  der eigenen Aktivität und zwei lokalen Vergleichssignalen seine
  mittlere Antwort und zwei regularisierte Steigungen. Die
  Abweichung vom Aktivitätssollwert 0,5 liefert den Korrekturbedarf.
* Ein Kandidat erhält Evidenz, wenn seine Aktivität zusammen mit
  einem passenden Korrekturbedarf auftritt. Das Vorzeichen seiner
  Quelle bestimmt, welche Richtung günstig ist. Die Quellenergie
  normiert die Wahl des nächsten Partners und die Gewichtsänderung.
  Die [Kontaktregel](../../src/development/local_pairing.rs)
  lässt pro Fenster höchstens einen neuen Kontakt zu.
* Der Test gibt die mögliche Verschaltung, erregende und hemmende
  Zelltypen, zwei Vergleichssignale, den Sollwert und die Auswahl
  der Lernzeitpunkte vor. Die [Rezeptoren](local-scarcity.md)
  passen sich lokal an. Ein Paar zählt, wenn beide Kanäle zwischen
  zwei Beobachtungen die Seite ihrer jeweiligen Schwelle wechseln.
  Es gelten alle passenden [Vorgänger der letzten vier](local-lags.md).
  Die Regel bevorzugt damit gezielt gemeinsame Wechsel. Ob sie
  bei beliebigen unstrukturierten Signalen hilft, bleibt offen.

## Vollständig gelöste Durchgänge

Jede Spalte steht für zwei Einschalthäufigkeiten in Sechzehnteln.
Eine Lösung erfordert alle 3.072 korrekten Antworten im Prüfraster
mit wechselndem Hintergrund und Reizstärken. Die letzte Spalte zählt
Graphen mit sieben vollständigen Lösungen bei getrenntem Training.

| Partner oder Eingriff | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 | Summe | Alle sieben |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Beide lokal** | 79 | 78 | 75 | 79 | 64 | 66 | 67 | **508** | 48 |
| Nur E lokal | 75 | 69 | 61 | 67 | 17 | 25 | 32 | 346 | 8 |
| Nur I lokal | 71 | 57 | 57 | 57 | 4 | 5 | 6 | 257 | 2 |
| Beide zufällig | 68 | 33 | 35 | 36 | 0 | 0 | 0 | 172 | 0 |
| E später gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| I später gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Voriges Fenster | 73 | 72 | 76 | 72 | 56 | 59 | 63 | 471 | 23 |
| Rate bleibt 0,10 | 66 | 60 | 56 | 61 | 55 | 52 | 55 | 405 | 8 |

Auf den drei seltensten Wechselbedingungen gelingen lokal 197 von
240 Durchgängen. Mit nur erregender lokaler Wahl sind es 74, mit
nur hemmender 15, bei zufälliger Wahl null. Bei häufigeren Wechseln
ist das Zusammenspiel schwächer. Die Differenz der E-Effekte bei
lokaler und zufälliger I-Wahl beträgt in den sieben Spalten
+1, −15, −8, −9, +43, +36 und +29. Der Gesamteffekt von +77
entsteht überwiegend dort, wo im Mittel nur 54 bis 55 Lernfenster
zur Verfügung stehen. Bei zwei gleich häufigen Reizen sind es
über 1.000. Eine kausale Zuordnung allein zur Zahl der Fenster
erlaubt dieser Vergleich nicht.

| Vergleich, über die andere Wahl gemittelt | Gewinn | Positive Graphen | Negative Graphen |
|---|---:|---:|---:|
| Erregende Partner lokal | 212,5 | 77 | 0 |
| Hemmende Partner lokal | 123,5 | 67 | 1 |
| Wechselwirkung beider Wahlen | 77 | 43 | 13 |
| Aktuelles gegenüber vorigem Fenster | 37 | 40 | 15 |
| Rate halbiert nach Update 16 | 103 | 60 | 6 |

Die Hauptbedingung verfügt über 5.353 erregende und 3.607 hemmende
Kontakte. Die Zufallswahl tauscht tatsächlich 5.197 bzw. 3.491
Partner aus. Jede Variante lernt alle Beträge selbst ab null.
Mit vorgeschriebenen Originalpartnern werden die ursprünglichen
Kontakte, Gewichte und Antworten exakt reproduziert.
Die verschiedenen Anzahlen erschweren einen Vergleich pro Kontakt.
Die zeitliche Lage der Schätzung bleibt mit 37 zusätzlichen
Lösungen unter der geforderten Differenz von 40.

## Reproduktion

~~~sh
cargo test --release --locked --features development --example local_circuit
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/recruitment.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/recruitment.py /tmp/new-recruitment --run
~~~

Die [Prüfung](local-circuit/recruitment.py) rekonstruiert die
gekreuzten Wahlen, die Paarungen und das Antwortgitter aus den
[Messungen](local-circuit/recruitment). Der CPU-Lauf benötigte
639,69 s und 13.088 KiB maximalen RSS ohne Übersetzung und
getrennte Prüfung.

Im [Vergleich mit laufenden Summen](local-statistics.md) bleiben
alle Partnerwahlen auf diesen 560 und 280 neuen Verläufen erhalten.
