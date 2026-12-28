# Seltene Reize werden erkannt, doch die Schaltung bleibt unvollständig

Die lokale Regel erkennt **alle 139.820 gemeinsamen Wechsel** der
sieben Verteilungen. Bei zwei Reizen mit jeweils 1/16 Häufigkeit
löst dennoch **kein einziger der 40 Graphen** das ganze Prüfgitter.
Das gilt auch mit vollständiger Information über die Anwesenheit
beider Reize beim Lernen. Von den zwei [vorab festgelegten Zielen](local-scarcity-protocol.md)
ist die Erkennung erfüllt, der funktionale Erfolg verfehlt.

## Wie viele Lerngelegenheiten bleiben?

Die [Eingangsstufe](../../examples/local_circuit/background.rs)
vergleicht jedes Rezeptorsignal mit dem Mittelpunkt zwischen dem
kleinsten und größten Wert der letzten abgeschlossenen 256
Beobachtungen. Die beiden Eingangskontakte lernen nach diesem ersten
Fenster nur noch oberhalb dieser Schwelle. Ihre neuronale
Signalübertragung bleibt aktiv. Bei jedem gemeinsamen Wechsel gelten
beide Beobachtungen als Lernbeispiele. Nach jeweils 16 Paaren kann
ein Kontakt zum Empfänger entstehen. Die vorhandenen Kontaktstärken
werden dabei aktualisiert. Pro Graph gibt es 8.064 nicht überlappende
Reizpaare nach der Anfangsphase.

| Aktivierung je Kanal | Echte Wechsel gesamt | Lernfenster je Graph | Gebildete Kontakte je Graph | Vollständig / 40 | Mittlere Fallquote |
|---|---:|---:|---:|---:|---:|
| 8/16 und 8/16 | 80.127 | 124,70 | 16 | 36 | 97,80 % |
| 2/16 und 2/16 | 15.664 | 24,08 | 16 | 17 | 83,19 % |
| 14/16 und 14/16 | 15.296 | 23,45 | 16 | 13 | 83,76 % |
| 2/16 und 14/16 | 15.371 | 23,58 | 16 | 15 | 80,88 % |
| 1/16 und 1/16 | 4.449 | 6,50 | 6,50 | 0 | 49,38 % |
| 15/16 und 15/16 | 4.456 | 6,45 | 6,45 | 0 | 48,95 % |
| 1/16 und 15/16 | 4.457 | 6,48 | 6,48 | 0 | 46,93 % |

Eine Lösung erfordert alle 3.072 Entscheidungen bei drei
Hintergründen und 31 aktiven Stärken je Kanal. In der mittleren
Fallquote zählen Ruhe, die beiden Einzelreize und der Doppelreiz
je gleich viel. In den letzten drei Zeilen verfehlt das intakte Netz
jeden Einzelreiz. Die wenigen gebildeten Kontakte erklären die
Gelegenheit zum Lernen, ihre bloße Zahl beweist keine Ursache.
Bei den mittleren Häufigkeiten entstehen bereits alle 16 möglichen
Kontakte. Auch dort gibt es erhebliche Ausfälle.

## Kontrollen

Alle Zellen einer Spalte stammen aus denselben 40 Startgraphen
15751 bis 15790. Gezählt sind vollständige Lösungen. Bis auf die
letzte Kontrolle erhält keine Lernregel die Anwesenheitsbits.

| Verfahren | 8/8 | 2/2 | 14/14 | 2/14 | 1/1 | 15/15 | 1/15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mittelwert der Zellabgabe über 64 | 36 | 4 | 11 | 18 | 0 | 4 | 0 |
| Bereichsmitte der Abgabe über 64 | 36 | 5 | 14 | 9 | 0 | 0 | 0 |
| Bereichsmitte am Rezeptor über 64 | 36 | 3 | 14 | 8 | 0 | 0 | 0 |
| Bereichsmitte am Rezeptor über 256 | 36 | 3 | 13 | 8 | 0 | 0 | 0 |
| Zusätzlich selektive Änderung der Eingangskontakte | 36 | 17 | 13 | 15 | 0 | 0 | 0 |
| Danach neu entstandene Erregung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Danach neu entstandene Hemmung gesperrt | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Anwesenheitsbits bekannt, selektive Änderung | 35 | 12 | 17 | 13 | 0 | 0 | 0 |

Jede Spaltenüberschrift bezeichnet die beiden Zähler zur Basis
16. Gegenüber dem [früheren Versuch](local-background.md) haben
hier alle Bedingungen dieselbe längere Anfangsphase. Beide
Verfahren sind in [ActivityLevels](../../src/development/activity_levels.rs)
verfügbar. Sie speichern je Kanal Anfangsstatistiken und einen
Bezugswert unabhängig von der Länge der Beobachtungsfolge.

Die [hinreichende Trennbedingung](https://github.com/SirGator/NERVA_Math/blob/9ec7776/docs/local-background.md)
für die Rohwerte verlangt im vorigen Fenster Reiz und Hintergrund
und die eingehaltenen Amplitudengrenzen. Sie gilt für alle 35.280
Kanalvergleiche mit 256er-Fenstern. Bei 64 Beobachtungen gilt sie
für 141.780 von 142.800 Vergleichen. Die übrigen 1.020 enthalten
jeweils mindestens einen Erkennungsfehler. Eine neue extreme Spitze
oder eine lange Folge ohne Zustandswechsel kann die Bereichsmitte
weiterhin verfälschen.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/run.py scarcity /tmp/new-scarcity
python3 -B docs/research/local-circuit/scarcity.py /tmp/new-scarcity
python3 -B docs/research/local-circuit/scarcity.py
~~~

Die [Prüfung](local-circuit/scarcity.py) rekonstruiert beide
Eingangsgewichte, alle Aufnahmeentscheidungen je Bedingung als
Zählwerte und alle 6.881.280 Ausgaben aus den [protokollierten
Kontakten](local-circuit/scarcity.tsv.xz). Der [native Lauf](local-circuit/scarcity-resources.tsv)
brauchte 287,83 s und maximal 12.768 KiB RSS. Eine erneute Ausführung
von `background` mit der gemeinsamen Vergleichsstatistik ergibt
eine bytegleiche Ergebnistabelle über 5.280 Zeilen.

[Häufigere lokale Änderungen](local-frequency.md) prüfen, wie sich
die verfügbare Zahl von Lerngelegenheiten bei gleichem Reizbudget erhöht.
