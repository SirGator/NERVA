# Baby-0 in der Offline-VM

Der Integrationslauf verwendet Framework `481f1d1` und NERVA_Modell
`ca44e50`. Die native `ndm1`-Binärdatei wurde aus diesen Ständen
mit `cargo build --offline --locked --release --example ndm1`
in einem separaten Checkout gebaut. Das Modell verarbeitet Bilder
der dedizierten Debian-Live-VM und übermittelt seine Aktionen an
das virtuelle Eingabegerät. Der Gast startet ohne Netzwerkschnittstelle.

Die drei Arme verwenden Seed 86000, Sensorseed 8600, identische
Schrittziele und eigene neue Sitzungspfade. Nach Schritt 30 werden
Modell und Gast beendet und gemeinsam aus dem gespeicherten
Checkpoint wiederhergestellt. Das Audit überprüft den vollständigen
bestätigten Journalpräfix einschließlich Bildkontinuität,
Modellschritten, Aktionenzustellung und Zuordnung zwischen
Gast- und Modellcheckpoint.
[Baby-0-Startanleitung](https://github.com/SirGator/NERVA_Modell/blob/ca44e50/research/baby0/README.md)

Aus `NERVA_Modell/research` mit gesetztem `BABY0_BINARY` und
einem neuen Ausgabeverzeichnis in `RUN` ausführen.

```sh
for arm in joint frozen random; do
  python3 -m baby0.run "$RUN/$arm" --seed 86000 --sensor 8600 \
    --arm "$arm" --batch --steps 30 --every 15
  python3 -m baby0.run "$RUN/$arm" --resume --batch --steps 60 --every 15
  python3 -m baby0.audit "$RUN/$arm"
done
```

| Arm | Bestätigte Schritte | Gewichtsänderungen | Wachstumszähler | Ausgelöste Funktionen |
| --- | ---: | ---: | ---: | --- |
| Lernen und Entwicklung | 60 | 5.181 | 94 | Bilderbuch 10 |
| Eingefroren | 60 | 0 | 0 | Bilderbuch 13, Formen 1 |
| Zufall | 60 | 0 | 0 | Bilderbuch 6, Zeichnen 6 |

Alle drei Arme bestanden das Audit mit vier Checkpoints, einer
Wiederaufnahme und null unbestätigten Journalbytes. In allen
Manifesten stimmen die Binärdatei, das Abbild und die
Startkomponenten überein. Die Funktionenzähler messen ausgelöste
Gastaktionen. Der Lauf umfasst einen Seed und sechs Sekunden
Modellzeit je Arm. Er prüft die technische Integration und liefert
keinen Nachweis für gezielten Fähigkeitserwerb oder einen Vorteil
gegenüber Zufall.
[Auditdaten](baby0-integration.json)

## Fortsetzung bis Schritt 600

Die erste Serie bleibt als eigener Checkpoint erhalten. Für die
Fortsetzung wurden die drei Sitzungspfade kopiert und ab Schritt
60 mit derselben nativen Binärdatei fortgeführt. Die VM-Prozesse
der drei Arme liefen in separaten Gastinstanzen gleichzeitig.
Das Audit umfasst den gesamten Verlauf ab Schritt null.
Zeitwerte unter dieser Hostlast dienen der Dokumentation und
keinem isolierten Durchsatzvergleich.

```sh
python3 -m baby0.run "$FORK" --resume --batch --steps 600 --every 180
python3 -m baby0.audit "$FORK"
```

| Arm | Schritte | Gewichtsänderungen | Wachstumszähler | Funktionsauslösungen gesamt | Verschiedene Funktionen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lernen und Entwicklung | 600 | 429.320 | 312 | 104 | 3 |
| Eingefroren | 600 | 0 | 0 | 96 | 4 |
| Zufall | 600 | 0 | 0 | 79 | 7 |

Alle drei Arme bestanden das Audit mit acht Checkpoints, zwei
Wiederaufnahmen und null unbestätigten Journalbytes. Der
lernende Arm blätterte 73-mal und konzentrierte sich damit auf
eine Aktivität. Die Zufallskontrolle löste insgesamt weniger,
aber mehr verschiedene Funktionen aus. Beide Zahlen beschreiben
Verhalten ohne vorgegebene Aufgabe. Der Test umfasst einen
Seed und je 60 Sekunden Modellzeit. Ein erfolgreicher Transfer
auf neue Ausgangssituationen wurde nicht geprüft.
[Auditdaten der Fortsetzung](baby0-continuation.json)

## Zwei Modellseeds bis Schritt 1.200

Die drei Sitzungen von Seed 86000 wurden erneut kopiert und ab
Schritt 600 fortgesetzt. Seed 86001 startete mit derselben
Modellbinärdatei, derselben Offline-VM und demselben Sensorseed
8600. Beide Modellseeds verwenden die Arme Lernen und Entwicklung
(`joint`), eingefrorene Modellparameter (`frozen`) und native
Zufallsaktionen (`random`). Der Ablauf pausiert nach den
Schritten 30, 60 und 600. Die Arme liefen als getrennte Gäste
teilweise gleichzeitig.

Für Seed 86001 die Startanleitung mit `--seed 86001` verwenden,
danach je Arm folgende Wiederaufnahmen ausführen. Für Seed
86000 kann der vorhandene Checkpoint bei Schritt 600 aus einer
Kopie fortgesetzt werden.

```sh
python3 -m baby0.run "$FORK" --resume --batch --steps 60 --every 15
python3 -m baby0.run "$FORK" --resume --batch --steps 600 --every 180
python3 -m baby0.run "$FORK" --resume --batch --steps 1200 --every 200
python3 -m baby0.audit "$FORK"
```

Die Auswertung erfasst bestätigte Gast-Funktionsauslösungen und
wertet die Schritte 1–600 und 601–1.200 getrennt aus. Die
Testumgebung vergibt keine Aufgabe. Eine Auslösung kann deshalb
auch durch zufällige Navigation oder wiederholte Betätigung
derselben Funktion entstehen.

| Modellseed | Arm | Auslösungen 1–600 | Auslösungen 601–1.200 | Verschiedene Funktionen gesamt | Gewichtsänderungen gesamt | Wachstum gesamt |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 86000 | Lernen und Entwicklung | 104 | 85 | 3 | 1.097.284 | 314 |
| 86000 | Eingefroren | 96 | 95 | 5 | 0 | 0 |
| 86000 | Zufall | 79 | 91 | 7 | 0 | 0 |
| 86001 | Lernen und Entwicklung | 103 | 89 | 4 | 770.320 | 288 |
| 86001 | Eingefroren | 65 | 77 | 5 | 0 | 0 |
| 86001 | Zufall | 89 | 89 | 5 | 0 | 0 |

Jeder Lauf deckt 120 Sekunden Modellzeit ab. Alle sechs Journale
bestanden das Audit mit jeweils elf Checkpoints, drei
Wiederaufnahmen und null unbestätigten Bytes. Die ersten
600 Schritte der fortgesetzten Sitzungen von Seed 86000
sind bytegenau erhalten. Die vier Python-Labortests,
die technische Prüfung der archivierten Belege und sieben
Rust-Sensory-Tests des Referenzstands bestanden.

Die lernenden Arme lösten insgesamt mehr Gastfunktionen
aus als der Zufallsarm desselben Seeds. Sie nutzten dabei
weniger verschiedene Funktionen. Im zweiten Zeitfenster
entfielen bei Seed 86000 alle 85 Auslösungen auf Blättern.
Bei Seed 86001 verteilten sich 89 Auslösungen auf Farbe (68)
und Zählen (21). Die Lernläufe zeigen damit wiederholte
Nutzung weniger Funktionen, bei zwei Seeds mit
unterschiedlichen Schwerpunkten. Ein Vergleich gezielter
Fähigkeiten nach einem Wechsel der Ausgangssituation
steht aus.
[Audits und Funktionszähler](baby0-two-seeds.json)

## Effektive Funktionsvielfalt

Für ein Zeitfenster mit Auslösungszahlen `cᵢ` berechnen wir
`D = (Σ cᵢ)² / Σ cᵢ²`. Ein Fenster ohne Auslösung erhält
den Wert null. Bei gleich häufigen Auslösungen entspricht
`D` der Zahl genutzter Funktionen. Eine dominante Funktion
zieht den Wert Richtung eins. Lean beweist für nichtleere
Fenster die Grenzen eins und Anzahl beobachteter Funktionen
sowie die Invarianz bei gemeinsamer Skalierung aller Zähler.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/blob/b945e5f/research/lean/Research/ActionChoice/EffectiveVariety.lean)

| Modellseed | Arm | D bei Schritt 1–600 | D bei Schritt 601–1.200 |
| ---: | --- | ---: | ---: |
| 86000 | Lernen und Entwicklung | 1,794 | 1,000 |
| 86000 | Eingefroren | 3,902 | 1,549 |
| 86000 | Zufall | 4,283 | 2,747 |
| 86001 | Lernen und Entwicklung | 1,613 | 1,564 |
| 86001 | Eingefroren | 2,587 | 3,196 |
| 86001 | Zufall | 1,965 | 2,688 |

Die Werte stammen aus den ganzzahligen Funktionszählern der
beiden Zeitfenster. Die lernenden Arme weisen in beiden
Fenstern und bei beiden Seeds die geringste effektive Vielfalt
auf. Der Wert beschreibt, wie stark sich das Verhalten auf
bestimmte Funktionen konzentriert. Für einen Transfervergleich
wird zusätzlich eine vorab festgelegte Zielfunktion benötigt.
Auf gepaarten neuen Ausgangssituationen lässt sich dann für
jeden Arm die Erfolgsquote innerhalb einer festen Schrittgrenze
messen, ergänzt um die Schritte bis zum ersten Erfolg und die
effektive Vielfalt als Verhaltensdiagnostik.

## Zielauslösung nach kontrollierter Cursorverschiebung

Aus den beiden lernenden Gast-Checkpoints bei Schritt 1.200
starten je zwei Proben mit acht regulären Cursorbewegungen.
Seed 86000 startet links oder oberhalb seiner gespeicherten
Position mit Blättern als Zielfunktion. Seed 86001 startet
rechts oder unterhalb mit Farbe als Zielfunktion. Die Ziele
wurden aus den dominierenden Aktivitäten des zweiten
600-Schritt-Fensters gewählt. Je Start werden vier Modellarme
mit demselben Gastzustand, exakt gleicher Startaufnahme und
derselben Cursorposition geprüft. Der frische Kontrollarm
verwendet denselben Modell- und Sensorseed.

Die Probe erfasst bis Schritt 60 die erste bestätigte
Zielauslösung. Das Ziel steht dem Modell als Eingang
nicht zur Verfügung. Lernen bleibt in den lernenden Armen
aktiv. Die sichtbaren Startbilder blieben nach der
Cursorverschiebung unverändert. Damit variiert diese
Prüfung die physische Ausgangsposition bei gleicher
Bildinformation.

| Seed und Verschiebung | Ziel | Nach Lernen | Frisch | Eingefroren | Zufall |
| --- | --- | ---: | ---: | ---: | ---: |
| 86000 links | Blättern | 16 | 2 | 10 | 1 |
| 86000 oben | Blättern | — | — | — | — |
| 86001 rechts | Farbe | — | 15 | 14 | — |
| 86001 unten | Farbe | — | — | — | — |

Die Zahlen geben den ersten Trefferschritt an. Der lernende
Checkpoint trifft in 1/4 Proben, der frische sowie der
eingefrorene Vergleich jeweils in 2/4 und Zufall in 1/4.
In der einzigen erfolgreichen Probe benötigt der lernende
Checkpoint mehr Schritte als alle Kontrollen. Zwei
Versuchsstarts lieferten ein abweichendes Bild bei der
Wiederherstellung beziehungsweise nach der Verschiebung.
Für die Auswertung wurden sie aus demselben Checkpoint
mit exakt passender Aufnahme neu gestartet. Die 16
gültigen Proben besitzen lückenlose Bildprüfsummenketten.
Der Versuch zeigt keinen messbaren Vorteil bei der
Zielauslösung nach der Cursorverschiebung.
[Proben und Prüfsummen](baby0-transfer-probe.json) ·
[Ausführung](https://github.com/SirGator/NERVA_Modell/blob/95499a5/research/baby0/README.md#gepaarte-probe-nach-einer-cursorverschiebung)

### Reproduzierbare Auswertung

Das Auswertungsmodul in NERVA Modell (Commit `b9d1299`)
berechnet den Bericht direkt aus den 16 Gastproben. Bei
erneuter Auswertung aller Rohdateien war die JSON-Ausgabe
bytegleich mit dem veröffentlichten Bericht.

```sh
# Aus NERVA_Modell/research mit RUNS als Pfad zu transfer-1200
python3 -m baby0.compare_transfer --steps 60 \
  "$RUNS/86000-left" "$RUNS/86000-up" "$RUNS/86001-right" "$RUNS/86001-down"
```
