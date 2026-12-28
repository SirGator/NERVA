# Wie entstehen erregende und hemmende Pfade?

## Positive Kovarianz verhindert den ersten Kontakt

Wir haben das [vorab festgelegte Reizprotokoll](local-circuit-protocol.md)
zuerst mit der vorhandenen Regel ausgeführt. Bei zwei positiven Eingängen
und einer ReLU-Zelle mit nichtnegativer Schwelle ist ihre Antwort auf
beide Reize mindestens so groß wie die Summe ihrer Einzelantworten.
Bei gleich häufigen Reizfällen und einer Zielantwort nur auf die
Einzelreize folgt aus der
[Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/7527f44/src/NERVA/Development/LocalCircuit.lean)

    Kovarianz = (x10 + x01 − x00 − x11) / 8 ≤ 0.

In [zehn Graphen](local-circuit/covariance.tsv) erfüllte **keine von
640 Quellen** die Schwelle 0,000001. Die größte Abweichung von der
Rechnung betrug 2,99 × 10⁻⁸ oder weniger. Alle drei Rangfolgen
lieferten leere Vorschläge. Eine Zufallsauswahl ohne diese Schwelle
schlug in jedem Graph einen Kontakt vor. Ein Kontakt allein belegt
keine Lösung der Aufgabe. Die Schranke benutzt die gleich häufigen
Fälle und die angegebene Antwortform. Andere Zellfunktionen,
bestehende Rückkopplungen oder andere Reizfolgen können das Ergebnis ändern.

## Reproduktion

Vom Repository-Stamm aus, Linux, eine CPU je Prozess. Der erste Lauf
brauchte rund 0,0025 Sekunden bei 12.980 KiB maximalem RSS inklusive
Start und Auswertung, ohne Übersetzung. Die archivierten Tabellen
lassen sich ohne Neuberechnung prüfen.

```sh
python3 -B docs/research/local-circuit/run.py covariance /tmp/nerva-circuit
python3 -B docs/research/local-circuit/run.py
cargo test --release --locked --features development --example local_circuit
```

## Lokale Korrektur mit einem angeregten Beispiel

Die [neue Regel](../../src/development/local_pairing.rs) misst pro
möglichem Kontakt nur Anzahl, Quellenergie und das Produkt aus
Quellaktivität und lokaler Antwortänderung. Der Empfänger reagiert
zuerst frei. Im nächsten Schritt bringt ein äußerer Reiz ihn in die
vorgegebene Aktivität. Für ein positives Quellsignal begünstigt ein
Defizit erregende Kontakte und ein Überschuss hemmende. Aus den vier
Messungen entsteht ein gemeinsamer Vorschlag zur lokalen Gewichtsänderung.
Die Zwischenzellen behalten währenddessen ihre zufällig verteilten
Eigenschaften. Der Startgraph legt bereits zwei Verarbeitungsstufen,
die Polaritäten und den Kandidatenkreis fest. Alle 16 letzten Verbindungen
und ihre Beträge werden gemeinsam gelernt.

### Auswahl und Prüfung

Die [90 Entwicklungsversuche](local-circuit/development.tsv) ergaben
bei η = 0,05 nach 32 Durchgängen **9/10** vollständig richtige Graphen.
Nach 128 und 512 Durchgängen waren es je 4/10. Bei der längeren Übung
sanken die Einzelreizfehler auf diesen Graphen nicht weiter, während
statt 2 nun 33 und 39 von 4.410 Doppelreizen falsch waren. Wir haben
den besten vorab definierten Zeitpunkt eingefroren.

Auf den [40 weiteren Startgraphen](local-circuit/confirmation.tsv)
zählte pro Fall nur die unmittelbare freie Antwort. Ausschließlich
Reize der Stärke eins wurden trainiert. Die vier Fallquoten für Ruhe,
A, B und beide gehen gleich stark in die letzte Spalte ein.

| Lernbedingung oder Eingriff | Vollständig von 40 | A von 840 | B von 840 | Beide von 17.640 | Mittel |
|---|---:|---:|---:|---:|---:|
| Lokale Korrektur | 34 | 837 | 838 | 17.601 | 99,80 % |
| Erregende Kontakte blockiert | 0 | 0 | 0 | 17.640 | 50,00 % |
| Hemmende Kontakte blockiert | 0 | 837 | 838 | 0 | 74,85 % |
| Beide Pfade wieder offen | 34 | 837 | 838 | 17.601 | 99,80 % |
| Koinzidenz ohne freie Antwort | 0 | 840 | 840 | 0 | 75,00 % |
| Unabhängiger zweiter Reiz | 0 | 28 | 97 | 0 | 28,72 % |
| Kein zweiter Reiz | 0 | 0 | 0 | 17.640 | 50,00 % |
| Gleichbleibender Antrieb | 0 | 47 | 19 | 618 | 27,84 % |
| Zufallsquellen, gleiche Wachstumsfolge | 1 | 127 | 116 | 17.625 | 57,21 % |
| Dieselben Zufallsquellen von Beginn an | 2 | 270 | 224 | 17.569 | 64,60 % |

Der erste erregende Kontakt entstand immer im ersten Durchgang.
Der erste hemmende kam einmal im fünften und 39-mal im sechsten hinzu.
Am Ende blieben je Graph fünf bis acht erregende und acht bis elf
hemmende Quellen aktiv. Das Blockieren hemmender Pfade veränderte
hier keinen der Einzelreiztreffer und zerstörte jede korrekte
Doppelreizentscheidung. Die erneute Freigabe reproduzierte alle
Messwerte. Beide vorher festgelegten Kriterien sind erreicht.
Die 484 Eingabepaare eines Graphen sind keine unabhängigen Versuche.

Die Wahl der Verbindungen gelang unter einem informativen zweiten
Reiz direkt am Empfänger. Wie diese Spezialisierung ohne Zielreiz
entstehen kann, wie sie sich auf andere Aufgaben überträgt und wie
lange die Bildung im laufenden Netz stabil bleibt, ist damit offen.
Die Vorlage eines Beispiels im Training entfällt bei der Auswertung.

### Weitere Reproduktion

```sh
python3 -B docs/research/local-circuit/run.py development /tmp/nerva-circuit
python3 -B docs/research/local-circuit/run.py confirmation /tmp/nerva-circuit
python3 -B docs/research/local-circuit/check.py /tmp/nerva-circuit
```

Der Prüfer benötigt NumPy. Ohne Verzeichnisargument prüft er das
Archiv. Er rekonstruiert aus Startwert, Quell-IDs und Endgewichten
sämtliche Antworten auf dem Reizgitter mit einer separaten Rechnung
und kontrolliert die Vergleichsgraphen, die Reihenfolge der
Polaritäten sowie die unveränderte Lösung nach den Eingriffen.
Die Entwicklungsserie brauchte 0,96 s bei 13.048 KiB maximalem RSS,
die Prüfung 1,44 s bei 13.052 KiB für alle Bedingungen einschließlich
Laufzeitproben. Das sind Messwerte der kleinen CPU-Aufgabe.

[Fortsetzung mit lokalen Aktivitätsstatistiken ohne Antwortvorgabe](local-decorrelation.md)
