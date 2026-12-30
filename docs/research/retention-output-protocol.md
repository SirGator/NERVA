# Beeinflusst die alte Regel eine inzwischen falsche Ausgabe?

## Anlass und Geltung

Im [Entwicklungsversuch][probe] konnte eine neu kalibrierte lineare
Auslese an AB viele Ziffern vorhersagen. Die Kalibrierung verwendete
aber selbst die alten Ziele. Sogar der Anfangsgraph lieferte ihr
verwertbare Information. Jetzt soll die **native Entscheidung** ohne
jede zusätzliche Kalibrierung untersucht werden.

Das ist eine ergänzende Beschreibung zu den [festen Hauptvergleichen](retention-protocol.md).
Die ersten fünf Trainingsblöcke, ein Einzelfall und frühere Diagnosen
liegen vor. Auch einzelne Logits der ersten Aufgabenform sind bereits
verfügbar. Der hier definierte gemeinsame Vergleich von Lernwelt,
Kategorienreihenfolge und Bezugsname wurde noch nicht berechnet.
Diese Festlegung erfolgt vor dem ersten solchen Vergleich. Alle
bisherigen Hauptkriterien bleiben bestehen. Die Zusatzprüfung liefert
keine neuen unabhängigen Netzinitialisierungen.

## Welche Fragen werden geprüft?

Nimm in jeder der beiden Aufgabenformen die jeweilige vollständige
Stichprobe von 24 Starts. Der technische Start 18704 gehört nur zum
Funktionstest. Verwende die [regulären Namenspaare](retention-spelling-protocol.md)
auf der ursprünglichen Testliste und zwischen Test und Validierung.
Prüfe ausschließlich die direkten A-Regelfragen mit **zwei verschiedenen
Kategorien**. Jede Anordnung zweier Namen hat zwei Reihenfolgen der
Kategorien, zwei Bezugsnamen und zwei Lernwelten. Es gibt also acht
freie Antworten je Anordnung. Dieser Achterblock ist nur ein Ausschnitt
der üblichen 16 Gegenproben.

Bei Start 18440 heißen die Buchstaben der Kategorien M und N. Die
erste Lernwelt ordnet M der Ziffer 1 und N der Ziffer 2 zu. Die zweite
kehrt diese Zuordnung um. Ein Beispiel für einen gemeinsamen Anfang
zeigt alle vier Fragen. Die Spalten geben die erwarteten freien Antworten
einschließlich Punkt an.

| Frage | Welt 12 | Welt 21 | Erwartetes Vorzeichen der Differenz zwischen Welten |
|---|---|---|---|
| `FGM\|FBN?FG` | `1.` | `2.` | positiv |
| `FGM\|FBN?FB` | `2.` | `1.` | negativ |
| `FGN\|FBM?FG` | `2.` | `1.` | negativ |
| `FGN\|FBM?FB` | `1.` | `2.` | positiv |

## Berechnung vor der ersten freien Antwort

Für jede Frage verwende die Logits des Graphen vor der ersten
Ausgabe. Die Zeichen konkurrieren weiterhin mit allen anderen
Zeichenports. Das Instrument erfasst die beiden Werte zusätzlich
zur tatsächlichen freien Ausgabe.

~~~text
Z = Logit(1) − Logit(2)
D = Z(Welt 12) − Z(Welt 21)
K = [D(01,links) − D(01,rechts) − D(10,links) + D(10,rechts)] / 8
~~~

01 bedeutet erste Kategorie am linken und zweite Kategorie am
rechten Namen, 10 die umgekehrte Anordnung. Der Divisor acht ist
die Zahl der beteiligten Antworten. K ist der mittlere vorzeichenrichtig
ausgerichtete Unterschied der Ziffernwerte. Eine rein additive
Verschiebung, die von höchstens zwei der drei Faktoren abhängt,
fällt beim Summieren heraus. Das gilt auch für eine Bevorzugung
der passenden Ziffer aufgrund der Kategorie ganz links, sofern
sie vom Bezugsnamen unabhängig ist. Die gleiche Auslöschung gilt
für eine Bevorzugung des linken oder rechten Bezuges unabhängig
von der tatsächlichen Kategorienanordnung.

Erhebe für jede Anordnung zusätzlich folgende Ereignisse.

- Alle vier D haben das geforderte strikte Vorzeichen. Gleichheit
  zählt als Fehlschlag. Als Empfindlichkeitsprüfung verlange jeweils
  zusätzlich einen Betrag größer als 0,1 beziehungsweise 0,5 Logitpunkte.
- In beiden Welten haben die acht einzelnen Z selbst die geforderten
  strikten Vorzeichen. Dieses Kriterium ist stärker als die bloße
  Änderung zwischen den Welten.
- Alle acht ersten Zeichen sind richtig. Alle acht freien Antworten
  einschließlich Punkt sind richtig. Zähle beides separat.
- Wiederhole die Untersuchung bei denjenigen Anordnungen, die nach A
  alle acht Antworten erfüllen und nach AB daran scheitern. Berichte
  dort die vier Vorzeichen, die acht Ziffernpräferenzen, die ersten
  Zeichen und die Rückkehr bei späterer Übung. Die Zugehörigkeit zu
  dieser Teilmenge wird nur anhand der **ursprünglichen** freien
  Antworten festgelegt.

## Zustände und Vergleiche

Prüfe C0, A, AB, nur B, A′ mit B, verteilte und geblockte Teilübung
sowie die kurze A-Regelübung auf anderen Namen ab AB. Ergänze bei
der ersten Grammatik das vollständige erneute Lernen und den
anschließenden Abstand, bei der zweiten den längeren B-Abschnitt
ab A. Vergleiche dieselben Fall-IDs über diese Stände. Bei C0 und
nur B müssen die Modellbytes in beiden Welten identisch sein und
alle D exakt null ergeben. Stimmen die frei erzeugten Antworten
nicht mit den Archiven überein, setze die Auswertung aus.

Berichte K und die Ereignisanteile für die 56 ursprünglichen und
die 128 neu gekreuzten Anordnungen getrennt. Teile letztere auch
nach gleichem Anfang, gleichem Ende, gemeinsamem Buchstaben an
verschiedenen Stellen und disjunkten Namen auf. Gib zusätzlich
die gepaarten Unterschiede AB gegenüber A′ mit B und gegenüber A
an. Bilde zuerst Mittel je Start, dann deskriptive 95-%-Intervalle
über ganze Starts wie im [Hauptprotokoll](retention-protocol.md).
Verwende für Anteile über Verlustfälle nur Starts mit tatsächlichen
Verlusten in dieser Teilmenge und nenne die Nenner.

## Was offenbleibt

K kann durch wenige große Unterschiede entstehen. Die vier
geforderten Richtungen prüfen deshalb die Konsistenz. Auch diese
Richtungen können zutreffen, wenn nur eines der beiden Netze die
Aufgabe beherrscht. Getrennte Ziffernpräferenzen und tatsächliche
Ausgaben zeigen, wie häufig beide davon Gebrauch machen. Ein Effekt
bei AB gegenüber A′ mit B belegt noch keinen isolierten Speicherort.
Die Vorgeschichten unterscheiden sich auch in den geübten Zeichen
und der Faktenbelegung. Es werden weder Logits korrigiert noch
Antworten beider Netze zu einem neuen Antwortsystem verbunden.
Ausbleibende Hinweise auf diesem Weg beweisen keine Zerstörung
der erlernten Zusammenhänge.

[probe]: https://github.com/SirGator/Nerva-Token/blob/ca9693608bd652cf0a2e2b2a14140664c1480dce/docs/benchmarks/recovery-probes.md
