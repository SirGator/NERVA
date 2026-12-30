# Zusatzprüfung der Namensbindung bei gleichen Buchstaben

## Warum eine weitere Prüfung nötig ist

Im [Hauptversuch](retention-protocol.md) kommen beide Buchstaben
der neuen Namen aus derselben Menge von acht Zeichen. Jede der
Listen für Validierung, Test und kurze Übung enthält jeden Buchstaben
an jeder Position genau einmal. Daher könnte eine Strategie, die nur
den ersten Buchstaben des gefragten Namens mit den ersten Buchstaben
der beiden angezeigten Namen vergleicht, bei gelernter Zuordnung
**alle direkten Regelfragen auf neuen Namen** lösen. Dasselbe gilt
für die letzte Stelle. Dieser Befund folgt aus der
[Konstruktion der Listen][tasks].

Auch die [Kombination mit verdoppelten Namen](retention-transfer-protocol.md)
lässt eine Abkürzung zu. Dort könnte die Unterscheidung zwischen
gleichen und verschiedenen Buchstaben genügen. Der erste Buchstabe
allein genügt in sieben von acht Anordnungen. Deshalb reicht die
Trefferquote über alle Anordnungen für diese Unterscheidung nicht aus.

Die Prüfungen der ersten Grammatik laufen bereits. Die ersten
[Messungen mit verdoppelten Namen][mixed] und der technische Start
18704 liegen vor. Dies ist eine **ergänzende, beschreibende**
Auswertung. Ihre Festlegung geht dem ersten Test der neu gekreuzten
regulären Listen voraus. Die ursprünglichen Vergleiche D1 und D2,
die Lernverläufe und ihre Bewertung bleiben bestehen.

## Ein einzelner Buchstabe muss einen Unterschied machen

Kombiniere jeden regulären Testnamen mit jedem regulären Namen der
Validierung, in beiden Reihenfolgen. Beide Listen enthalten für diese
Modelle ungeübte Namen. Die Prüfungen fanden bereits innerhalb der
Listen statt. Die 128 geordneten Paare zwischen ihnen wurden in
keiner Übung verwendet. Es gibt keine doppelt geschriebenen Namen.
Die Verwendung der Validierungsnamen begrenzt die Aussage auf diese
neue Zusammenstellung.

Für jedes Paar verwende die bisherigen vier Kategorienbelegungen
von A, beide Bezugsnamen und beide Welten. Beispiel für Start 18440
mit der Frage nach einer Regel.

| Eingabe | Welt 12 | Welt 21 |
|---|---|---|
| `FGM\|FBN?FG` | `1.` | `2.` |
| `FGM\|FBN?FB` | `2.` | `1.` |

Nur der letzte Buchstabe der Frage wechselt. Bei GF und BF wechselt
entsprechend nur der erste. Prüfe jede Aufgabe auch über einen
Verweis. Halte den Alias eines ungeordneten Namenspaars für beide
Richtungen, beide Ziele, alle Belegungen und beide Welten fest.
Verwende dafür einen weiteren Namen aus einer der beiden Listen,
dessen Zeichen in keinem der beiden Namen vorkommen. Wechsle im
Verweis nur den Bezug, die Frage bleibt fest. Prüfe alle Sollwerte
mit dem Interpreter der jeweiligen Grammatik.

| Beziehung der beiden Namen | Geordnete Paare | Beispiel |
|---|---:|---|
| Gleicher Anfang | 16 | FG und FB |
| Gleiches Ende | 16 | GF und BF |
| Ein Buchstabe an verschiedenen Stellen | 32 | FG und BF |
| Kein gemeinsamer Buchstabe | 64 | FG und AD |

Wiederhole die Aufteilung für die vorhandenen **direkten** Fragen
an gemischte Namen mit Doppelbuchstaben. Dort haben 16 Paare
gleichen Anfang, 16 gleiches Ende und 96 keinen gemeinsamen
Buchstaben. Die gleiche Position hat Vorrang. Verwende als
Ausgangsvergleich die 56 regulären Testpaare mit verschiedener
erster und verschiedener zweiter Stelle. Zeige die acht Umkehrungen
und die 48 disjunkten Paare getrennt.

## Festgelegte Modellstände

Verwende die vorhandenen CPU-Exporte und [freie Ausgabe][native] mit
zwei Zeichen und zwei Wartetakten. Pro Abfrage gibt es eine neue
Sitzung. Kein Training, keine Betriebsänderung und keine Ausgabehilfe.
Kontrolliere die Modellbytes und die Reihenfolge der Fragen. Berichte
beide Aufgabenformen getrennt mit ihren jeweiligen 24 Startfamilien.
18704 dient nur der Funktionsprüfung.

- C0, A, AB, nur B, A′ mit B. Die ungeübten Kontrollen nach nur B
  und auf C0 beginnen in beiden Welten mit demselben Graphen und
  haben für die neue Regel gegensätzliche Sollziffern.
- Die beiden Varianten mit erneuter A-Übung während B. Hier genügt
  für die Gegenprobe die neue Kreuzung regulärer Namen und der
  ursprüngliche Test. Es gibt keine Messung mit gemischten Namen
  an diesen beiden Punkten.
- Die Endstände der kurzen Übungen der alten Zuordnung an ungeübten
  Namen ab AB, A′ mit B, nur B und C0. Ergänze die kurze Übung
  an bekannten Namen ab AB.
- Erste Grammatik zusätzlich nach vollständigem erneutem A ab AB
  und nach dem folgenden B. Zweite Grammatik zusätzlich nach der
  längeren B-Phase ab A. Alle Fragen beziehen sich auf die
  ursprüngliche A-Zuordnung.

## Messung und Grenzen

1. Berichte pro Art der Frage und Paaren gleicher Beziehung den
   Anteil vollständiger Einzelantworten und vollständiger Gruppen
   mit 16 Antworten. Bei verschiedenen Kategorien zähle den Anteil
   der Bezugswechsel mit **beiden** richtigen Antworten und den
   Anteil, bei dem sich das erste Ausgabezeichen überhaupt ändert.
   Zähle zusätzlich die Wechsel, die auf derselben Anzeige in
   beiden Welten richtig ausfallen.
2. Zeige je Start, ob die bisherige Schwelle von 90 % Antworten
   und 25 % Gruppen bei gleichem Anfang und bei gleichem Ende
   jeweils erreicht wird. Zähle den gemeinsamen Erfolg. Berichte
   den gepaarten Unterschied der Wechselerfolge bei gleichem
   Anfang gegenüber gleichem Ende und die Abweichungen von den
   disjunkten Paaren. Mittlere Quoten und Unterschiede erhalten
   beschreibende 95-%-Intervalle wie im Hauptprotokoll. Leere
   Mengen bleiben offen.
3. Überprüfe an den tatsächlichen Fragen die erreichbare Leistung
   einer festen Positionswahl und eines Vergleichs der ersten oder
   der letzten Stelle mit Vorrang für die linke Seite bei Gleichheit.
   Wenn der beim Wechsel veränderte Buchstabe nicht verwendet wird,
   bleiben die Antworten innerhalb jedes solchen Paares gleich.
   Bei verschiedenen Kategorien ist höchstens eine der beiden
   Antworten richtig. Bei gleichen Kategorien können beide richtig
   sein. Die Grenze ist also 12 von 16 und keine vollständige
   Gruppe in der jeweiligen Teilmenge. Auf der Gesamtmenge der
   128 neuen Anordnungen erreicht die Einbuchstabenstrategie dagegen
   96,875 % Einzelantworten und 87,5 % Gruppen.

Ein korrekter Wechsel bei Veränderung eines einzigen Zeichens weist
dessen Einfluss für dieses Paar im eingefrorenen System nach.
Die beiden Arten von Wechsel können an verschiedenen Beispielen
gelingen. Selbst ein gutes Ergebnis auf beiden beweist keine
allgemeine Variablenbindung, keine sprachliche Bedeutung und keine
bestimmte interne Darstellung der Namen.

[tasks]: https://github.com/SirGator/Nerva-Token/blob/8d898d1a5ad4b36056c5ad326269302e1fd55d51/docs/benchmarks/tools/recovery/tasks.py
[mixed]: https://github.com/SirGator/Nerva-Token/tree/8d898d1a5ad4b36056c5ad326269302e1fd55d51/docs/benchmarks/recovery/confirmation
[native]: https://github.com/SirGator/Nerva-Token/tree/ae583f6389a89c6a87726f587718945393ca75a8
