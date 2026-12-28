# Lokale Empfindlichkeit bei unbekannten Reizstärken

Die beiden Eingänge können sich ohne Zielantwort auf unterschiedliche
Signalstärken einstellen. Mit der lokalen Anpassung lösen **37 bis 39
der 40 Graphen** alle 1.024 Reizfälle. Eine Kontrolle mit bekanntem
Maßstab löst gleich viele. Werden die beiden gelernten Gewichte vor
dem weiteren Wachstum vertauscht, bleiben 18 bis 19 vollständige
Lösungen. Beide [vorab festgelegten Kriterien](local-sensitivity-protocol.md)
für die zeitlich getrennte und gemeinsame Entwicklung sind erfüllt.

## Zwei lokale Regeln

Jeder Rezeptor speist eine eigene zweite Zelle über eine erregende
Synapse. Ihr Gewicht beginnt bei eins. Die Paarungsregel verwendet
die abgegebene Quellaktivität und die lokale Steigung der
[weichen Übertragung](local-amplitude.md) der empfangenden Zelle.
Sie lernt, deren Signalweitergabe zu erhöhen. Die Form der Kurve legt
den günstigen Bereich vorab fest. Die Regel erhält weder den
tatsächlichen Maßstab des Kanals noch die spätere Lösung.

Die nachgeschaltete Schaltung erkennt gemeinsame Wechsel der beiden
Rezeptoren, nutzt die [beidseitige Regel](local-window.md) und lässt
höchstens 16 erregende und hemmende Kontakte zum Empfänger entstehen.
Sie erhält dieselben binären Vergleichssignale in allen Bedingungen.
Die beiden anpassbaren Eingangskontakte existieren schon vor dem
ersten Reiz. Ihre Partner werden hier also nicht gelernt.

## Unabhängige Prüfung auf 15631 bis 15670

Pro Graph zwei unabhängig gezogene Kanalstärken von 0,40532 bis
1,58927, je Verteilung dieselben 8.192 Beobachtungspaare für jede
Variante. Bei getrennter Entwicklung lernt zuerst die Empfindlichkeit
während 256 Paaren. Danach wächst die E/I-Schaltung bei unveränderten
Eingangskontakten. Bei gemeinsamer Entwicklung sind beide Regeln
durchgehend aktiv. In der Prüfung bleiben alle Parameter fest.
Das Gitter verändert die beiden Reizstärken unabhängig um bis zu 30 %.

| Aktivierung je Kanal | Getrennt | Gemeinsam | Fest bei 1 | Fester Ausgleich für Nennreiz | Stärken bekannt | Gewichte vertauscht |
|---|---:|---:|---:|---:|---:|---:|
| 25 / 25 % | 37 | 38 | 0 | 21 | 37 | 18 |
| 50 / 50 % | 39 | 39 | 0 | 27 | 39 | 18 |
| 75 / 75 % | 38 | 39 | 0 | 21 | 38 | 19 |
| 25 / 75 % | 39 | 38 | 1 | 23 | 39 | 19 |

Die Zeilen wiederholen dieselben 40 Graphen. Eine getrennte Sperre
der gewachsenen E oder I beseitigt bei beiden lokalen Varianten
jeweils sämtliche vollständigen Lösungen. Bei gemeinsamer Entwicklung
treten alle Fehler beim Doppelreiz auf. Bei getrennter Entwicklung
kommen auch verpasste Einzelreize vor. Die verschiedenen Startzeiten
verändern zugleich die Zahl der Wachstumsgelegenheiten.

| Aktivierung | Mittel der vier Fallquoten getrennt | Gemeinsam |
|---|---:|---:|
| 25 / 25 % | 98,09 % | 99,93 % |
| 50 / 50 % | 98,75 % | 100,00 % gerundet |
| 75 / 75 % | 99,54 % | 99,99 % |
| 25 / 75 % | 99,76 % | 99,99 % |

## Warum der Abgleich funktioniert

Nach 32 Aktualisierungen liegt die aus dem gelernten Gewicht und
der tatsächlichen Rezeptorabgabe berechnete Aktivität bei Nennreiz
zwischen 3,993354 und 3,999747. Am Ende der gemeinsamen Entwicklung
ist der größte Abstand vom Maximum bei vier kleiner als 0,000002.
Die [Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/a1062a4/docs/local-sensitivity.md)
begrenzt den Abstand nach beliebigen Folgen aktiver und stiller
Fenster. Sie setzt einen konstanten aktiven Reiz, ausreichende
Gewichtskappe und einen Start auf dem ansteigenden Ast voraus.
Das ist keine Konvergenzaussage über das übrige Netzwerk. Im Versuch
ändern sich die aktiven Reizstärken erst während der Prüfung.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/run.py sensitivity /tmp/nerva-sensitivity
python3 -B docs/research/local-circuit/sensitivity.py /tmp/nerva-sensitivity
~~~

Die zweite Zeile rekonstruiert ohne Pfad die Eingangsgewichte aus
den Zufallsfolgen und prüft auf Basis der [Kontaktlisten](local-circuit/sensitivity.tsv)
die 1.638.400 Antworten mit NumPy. CPU-Prozesszeit 142,20 s, höchste
RSS 12.804 KiB. Der unveränderte Amplitudenversuch wurde mit
bytegleicher Ausgabe wiederholt.

Der [Versuch zum Reizwechsel](local-recovery.md) prüft dieselben
Pfade bei späteren Änderungen der beiden Kanalstärken.
