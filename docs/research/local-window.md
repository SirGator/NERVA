# Beide Seiten eines gemeinsamen Wechsels

**Die lokale Lernregel löst die Aufgabe ohne Zielreiz bei allen vier
untersuchten Reizverteilungen auf mindestens 34 der 40 neuen Graphen.**
Das [vorab festgelegte Kriterium](local-window-protocol.md) ist
erreicht. Bei bereits ausgeglichener Verteilung liefert auch eine
zufällige Auswahl gleich vieler Lerngelegenheiten 37 von 40 Lösungen.

Das Netzwerk verarbeitet jedes Ereignis. Während der Entwicklung
behalten mögliche Kontakte für genau eine weitere Beobachtung die
vorherige Aktivität. Wechseln beide benachbarten Vergleichszellen,
tragen die frühere und die aktuelle Beobachtung zur lokalen
[Regulation](local-decorrelation.md) bei. Über die Aufnahme in das
Lernfenster entscheidet allein der Wechsel. Der Empfänger bekommt
weder eine Antwort noch ein Fehlersignal von außen. Im Test arbeiten
ausschließlich die gebildeten Pfade.

## Auswahl und Bestätigung

Die [Auswahl auf zehn Graphen](local-circuit/windows.tsv) ergibt
bei 16 angenommenen Paaren pro Fenster und beidseitiger Beobachtung
in allen vier Verteilungen 9/10 vollständige Lösungen. Einseitig
waren es 7, 9, 8 und 5. Breitere Fenster lieferten bei demselben
Reizbudget weniger Gelegenheiten zum Aufbau von Kontakten.
Bei 64 Paaren lösten in der ersten und letzten Verteilung keine
Graphen die Aufgabe vollständig.

[Ergebnisse der Bestätigung](local-circuit/symmetric.tsv) mit
8.192 Beobachtungspaaren pro Graph. Jeder Eintrag außer der
letzten Spalte zählt Graphen mit 484 richtigen Entscheidungen.

| Aktivierung je Kanal | Beide Seiten | Nur zweite | Alle Paare | Zufall gleicher Anzahl | Mittlere Fallquote beider Seiten |
|---|---:|---:|---:|---:|---:|
| 25 / 25 % | 34 | 31 | 2 | 2 | 98,31 % |
| 50 / 50 % | 38 | 26 | 27 | 37 | 99,92 % |
| 75 / 75 % | 37 | 26 | 9 | 7 | 99,91 % |
| 25 / 75 % | 38 | 19 | 19 | 9 | 99,78 % |

„Nur zweite“ hat dieselben Eingaben, angenommenen Paare,
Aktualisierungszeitpunkte und Gelegenheiten zum Wachsen. Zu jeder
Aktualisierung tragen dabei halb so viele Beobachtungen bei.
Die letzten beiden Kontrollen nutzen beide Seiten. Sind die
erregenden oder die hemmenden Kontakte gesperrt, gelingt in keiner
Verteilung auch nur eine vollständige Lösung. Die vier
Verteilungen nutzen dieselben Graphen. Insgesamt wurden 40
verschiedene Initialisierungen geprüft.

## Was die Regel erklärt

Bei jedem gemeinsamen Wechsel ist jeder binäre Kanal genau einmal
aktiv. Deshalb ist die Häufigkeit für jeden einzelnen Kanal bereits
im kleinsten Fenster ausgeglichen. Der Anteil r der Wechsel
zwischen den beiden Einzelreizen schwankt noch. Die
[Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/655ead1/src/NERVA/Development/LocalDecorrelation.lean)
ergibt für 0 < r < 1 bei stiller Ruhe, mittlerer Antwort ρ und
exakt verschwindenden Kovarianzen eine Doppelantwort null und
zwei gleiche Einzelantworten ρ/r. Keine der Annahmen verlangt
exakt gleich viele Beobachtungen aller vier Reizfälle.

Die [vorherige Serie](local-change.md) nutzte weniger Eingaben und
andere Startwerte. Nur der Vergleich innerhalb dieser Tabelle
kontrolliert das. Hier sind nicht überlappende Ereignispaare und
ein fester Lernrhythmus vorgegeben. Die Rezeptoren sind binär und
unabhängig. Eine Folgerung für beliebige spikende, gekoppelte oder
sprachliche Signale wäre verfrüht. Auch hat ein schreibfreies
Ereignis weiterhin Rechenkosten.

## Reproduktion

```sh
for probe in windows symmetric
do
    python3 -B docs/research/local-circuit/run.py "$probe" /tmp/nerva-window
done
python3 -B docs/research/local-circuit/windows.py /tmp/nerva-window
```

Der letzte Befehl überprüft ohne Verzeichnisargument das Archiv mit
NumPy, einschließlich der Eingabefolgen, der Kontaktlisten und der
Entscheidungen. Die beiden CPU-Läufe dauerten 22,68 und 61,67 Sekunden
einschließlich der Auswertung, maximaler RSS 12.320 und 12.788 KiB.
