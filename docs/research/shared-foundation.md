# Gemeinsame Grundlage für NERVA Token und NERVA Sensory

NERVA Framework stellt Graph, Zell- und Synapsendynamik, Anschlüsse,
Lernregeln und Entwicklungsmechanismen bereit. Token und Sensory
besitzen jeweils ihre eigenen Netzwerke, trainierten Parameter,
Zeitachsen und Laufzeitzustände. Token verwendet die direkte
autoregressive Ausgabe und das dreiphasige Training. Sensory verwendet
die Kopplung an seine Umwelt und konfiguriert lokales Lernen auch im
Betrieb. NERVA Math beschreibt gemeinsame Eigenschaften mit den
jeweiligen mathematischen Voraussetzungen.

Dieser Stand ergänzt den [Framework-Entwicklungsplan](../framework-roadmap.md)
und das [Mechanismen-Inventar](../framework-2-inventory.md).
Der [Evidenzindex H70–H102](token-evidence-transfer.md) verknüpft die
Versuche und ihre Grenzen mit möglichen Übertragungen.

## Bestand und Integrationsgrenzen

| Bereich | Aktuelle Grundlage | Nächste Integrationsfrage |
|---|---|---|
| Graph und Laufzeit | Ein gemeinsamer `Network`-Typ. Sensory nutzt die ereignisbasierte `Simulation`, Token die kontinuierliche `IterativeExecution`. | Messgrößen für beide Zeitmodelle definieren und Graphänderungen jeweils am vorgesehenen Laufzeitrand anwenden. |
| Ein- und Ausgabe | Sensory verwendet `roots`, `nerves::Mapping` und zeitgestempelte Geräteereignisse. Token bindet feste Ein- und Ausgabezellen. | Die gemeinsame direkte Neuronenzuordnung ist verfügbar. Eine Token-Schnittstelle für den normalen Sensory-Betrieb braucht ein Vokabular und eine sensorische Aufgabe. |
| Neuronale und synaptische Zustände | Zellübergänge, kurzzeitige synaptische Prozesse und der lokale Auslöser aus H82 liegen im Framework. Sensory betreibt lokale Spike-Regeln. | Gemeinsame Schreibregeln anhand ihrer Eingangszustände, Zeitkonventionen und Ablationen vergleichen. |
| Plastizität und Regulation | Sensory schaltet Lernen, Entwicklung und Homöostase konfigurierbar. Token verwendet `PhaseScheduler`, lokales Oja und BPTT. | Unabhängig steuerbare Kurzzeitspuren, Langzeitgewichte, Zellparameter, Struktur und regionale Entwicklung überprüfen. |
| Regionen | `system::Region`, `NeuralSpace` und räumliche Felder besitzen überlappende Einflüsse und lokale Parameter. Sensory verwendet im Modell zusätzlich räumliche `AreaField`-Profile. Der direkte Token-Graph weist Ports und Innenzellen zu. | Vorhandene räumliche Mechanismen auf einen vergleichbaren Graphen anwenden und die Spezialisierung bei gleichen Budgets messen. |
| Synaptogenese | `development::DevelopmentPlan` bildet in der Ereignislaufzeit tatsächlich fehlende Kanten. Fast kann mit `ActivityFormation` anhand lokaler Aktivitätsbeobachtungen fehlende Kontakte erkennen. Token kann diese Kontakte in Entwicklung und Konsolidierung installieren. | Dieselben kontrollierten Zuordnungen in Token und Sensory lernen lassen und stärker prüfen, wann der Ausbau alte Fähigkeiten erhält. |
| Backend und Skalierung | Die Modelle teilen Rust-Bausteine. Continuous-CUDA unterstützt ausgewählte Fast-Pfade. Die Ereignisausführung und GPU-Vorhersage haben verschiedene Abdeckungen. | CPU/GPU-Parität für jeden übertragenen Mechanismus belegen. H101 liefert einen kurzen Lauf bei einer Million Zellen und 32.768 Tokens. Vollständiges Training und Sprachqualität bleiben offene Messungen. |

Der tatsächliche Sensory-Modellcode liegt derzeit in
[`NERVA_Modell/Modell`](https://github.com/SirGator/NERVA_Modell/tree/main/Modell).
`Nerva-Token` enthält Tokenizer, Datensätze, Sprachverlust und
Generierung. Die Arbeitskopien binden beide dasselbe Rust-Framework
als Pfadabhängigkeit ein.

## Erste gemeinsame Schnittstelle

[`ports::validate_indexed_neuron_ports`](../../src/ports/indexed_neurons.rs)
prüft, ob die beiden geordneten Listen auf lebende, paarweise
verschiedene Neuronen zeigen. Eine Eingabe liefert genau eine
`(NeuronId, Amplitude)`. Für kontinuierliche Beobachtungen
löst die Ausführung diese Identitäten auf die aktuelle Zeilenlage
auf. Die passive Ausgabe liest die so ausgewählten Aktivitäten.
Bei Strukturänderungen kann sich die Zeilenlage ändern.
Die Bindung über die stabile Neuron-ID bleibt gültig, solange
die Portzelle im Graphen erhalten ist.

[`ports::SparseNeuronPulse`](../../src/ports/sparse_pulse.rs) überlagert
zeitlich begrenzte Reize in fester Reihenfolge und hat Speicherbedarf
pro Kernellänge. Das Tokenmodell verwendet die gemeinsame Bindung,
Beobachtung und Reizüberlagerung. Die Gewichte des neuronalen
Graphen bestimmen die interne Verarbeitung. Temperatur,
Tokenwahrscheinlichkeiten und die Auswahl der Ausgabe bleiben
Teil des Sprachmodells. In Sensory können motorische Spikes
weiterhin über die zeitgestempelten Wurzeln und Nervenfasern
beobachtet werden.

Der [H82-Auslöser](../../src/learning/activity_release.rs) erhält
pro Quellzelle die Größe der Aktivitätsänderung. Nach einer
qualifizierenden Änderung signalisiert er die Freigabe, sobald
die Änderung einen relativen Schwellenwert unterschreitet. Die
Laufzeit liefert die Abtastzeitpunkte und entscheidet, wie das
Signal auf ihre Synapsenspuren wirkt. Token nutzt denselben
Auslöser im Fast-Strom bei Inferenz und Training.

Die Token-Wiederholungen von H102 reproduzieren Signalwege und
Relaisversuch bytegenau. Im Matrixexperiment stimmen die
Qualitätsdaten ohne Laufzeit und Speicherbelegung überein. Der
Sensory-Regressionsversuch vergleicht die Ankunftszeit, Neuron-ID und
Amplitude der Eingaben aus einem echten 8×8-Frame mit der Bindung
über die Bildfasern. Er liest Motoraktivität in Tastenreihenfolge
und prüft denselben Laufzeitzustand vor und nach der Beobachtung.
[Sensory-Porttest](https://github.com/SirGator/NERVA_Modell/blob/7c3bf742c6e493880467a5c0b0d3184765061c85/Modell/src/model/arrival_tape_tests.rs#L196)

## Gemeinsamer Prüfstand

1. **Framework.** Ausbreitung, aktive Pfade und Erhalt der
   Portidentitäten mit einem kleinen Graphen und kontrollierten
   Änderungen prüfen. Für H104 fehlen zu Beginn die Kanten zwischen
   dem getriebenen und dem auszulesenden Teil. Eine feste Topologie,
   Relaiswachstum und echte Kantenbildung erhalten vergleichbare
   Kantenbudgets. Messwerte sind neue erreichbare Paare und die
   gemessene Wirkung auf die Ausgänge.
2. **Token und Sensory.** Dieselben Voraussetzungen für den
   Mechanismus getrennt in einem Sprachtest und einem sensorischen
   Wahrnehmungs- oder Handlungstest herstellen. Das Verhalten
   beim Erlernen neuer Zuordnungen und der Erhalt alter Zuordnungen
   werden jeweils getrennt gemessen.
3. **Skalierung.** Erst nach der funktionalen Kontrolle Graphgröße,
   externe Ein-/Ausgangsbreite und Zeitbudget vergrößern. Laufzeit,
   Spitzenbelegung und Qualitätsverlauf zusammen archivieren.

H102 belegt, dass die aktuelle Relaisregel keine neue Erreichbarkeit
zwischen alten Zellen schafft. Die gemeinsame Formalisierung liegt
in `NERVA.Development.RelayPaths`. Die lineare Acht-Token-Referenz
bleibt im Token-Teil der Lean-Bibliothek.
[H102-Messungen](https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h102.md)

### Erster H104-Übergabetest

Im Drei-Zellen-Graphen bildet die ereignisbasierte M1-Regel anhand
lokaler Korrelation eine Kante von A nach B. Der
[Test](../../tests/m1_formation.rs) übernimmt dieselbe Kante über einen
`StructuralPlan` in einen separaten, bereits aktiven Fast-Graphen.
Zur gleichen Simulationszeit haben beide Zweige noch die gleiche
Aktivität und dieselben Port-IDs. Einen Tick später erreicht A den
Ausgang B mit rund 0,04214. Im festen Kontrollgraphen und beim Reiz
der Alternativquelle C bleibt B bei null.

Die Kantenauswahl dieses ersten Versuchs lief in der Ereignislaufzeit.
Der Fast-Graph startete ohne Kanten. Die späteren Versuche unten
prüfen die Kandidatensuche aus Fast-Aktivitäten und den Umbau eines
Graphen mit vorhandener synaptischer Vorgeschichte.

~~~bash
cargo test --locked --release --test indexed_ports
cargo test --locked --release --features development --test m1_formation
cargo test --locked --release --lib learning::activity_release
~~~

### Lokale Kontaktbildung in Fast

[`ActivityFormation`](../../src/development/activity_formation.rs) bindet
die nächstgelegenen fehlenden Quellen in einem konfigurierten Radius
um die freigegebenen Ziele. Der Beginn des Beobachtungsfensters benötigt
die aktuelle Graphgeometrie. Danach wächst der Speicher mit der Zahl
der gebundenen Kandidatenpaare. Jede Beobachtung betrachtet den letzten
Fast-Übergang. Gewertet wird die zentrierte Kovarianz zwischen der
vorherigen absoluten Quellaktivität und der aktuellen absoluten
Zielaktivität. Ein dauerhaft aktiver Nachbar erhält aus seiner
konstanten Aktivität allein keinen positiven Wert.

Mit `ActivityFormation::from_candidates` können beide Modelle den
Suchraum auf eine dünn besetzte Liste zulässiger Quell- und Ziel-IDs
einschränken, etwa mit `framework::contacts::sample_contacts` zwischen
Regionen. Entfernung, vorhandene Kontakte und Evidenzgrenzen gelten
weiter. Die Liste enthält lediglich Kandidaten. Der Beobachter legt
daraus keine Kante ohne lokale Aktivitätsevidenz an.

`observe_recording` verarbeitet dieselben Zustandsübergänge auch aus
einem bereits aufgezeichneten Vorwärtslauf. Eine Folge von n+1
Zuständen liefert genau n Beobachtungen. Zwischen zwei unabhängigen
Aufzeichnungen entsteht kein weiterer Übergang. Der Aufrufer wählt
aus, wie oft eine Aufzeichnung zählt. Die Zeitprüfung für Live-Daten
bleibt davon unabhängig. Die [Tests](../../tests/continuous_formation.rs)
vergleichen Live- und aufgezeichnete Daten und zeigen an einem
Gegenbeispiel, wie bloßes Verketten zweier Folgen fälschlich
eine neue Verbindung auslösen würde.

Die [Herleitung in Lean](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Development/ActivityFormation.lean)
beweist für reelle Zahlen die Übereinstimmung der laufenden Schätzung
mit der zentrierten Summe. Auch ohne einen Übergang zwischen Folgen
können unterschiedliche Mittelwerte einen zusätzlichen Term bilden.
`centered_per_recording` startet ein leeres Fenster, in dem nur die
Kovariation innerhalb der einzelnen Aufzeichnungen zählt. Die Summe
aller so zentrierten Produkte wird durch die Gesamtzahl der Übergänge
geteilt. Aufeinanderfolgende Live-Messungen bilden ein Segment.

`FormationSelection` bietet explizite Kontrollen für Entwicklungsversuche.
Die Voreinstellung `Covariance` verlangt für jede neu gebildete Synapse
die lokale Mindestevidenz. `Random` zieht zuerst Ziele und je Ziel
eine fehlende Quelle aus den zulässigen Kandidaten, unabhängig von
Aktivitäten. `RandomSource` erhält die Rangfolge der Ziele nach ihrer
besten lokalen Evidenz und zieht dann die jeweilige Quelle zufällig.
`RandomTarget` mischt nur die Ziele mit ausreichender Evidenz und
behält je Ziel die Quelle mit der stärksten Kovarianz. Alle Verfahren
verwenden dieselben räumlichen Grenzen, Mindestbeobachtungszahlen und
Budgets. Die beiden zufälligen Quellregeln erlauben auch Verbindungen
ohne eigene Mindestevidenz.

Die Regel schlägt pro Fenster höchstens eine Kante je Ziel und eine
konfigurierbare Gesamtzahl vor. Token setzt den Vorschlag explizit
zwischen Entwicklungssitzungen auf dem CPU-Backend um. In der
Konsolidierung gilt eine reduzierte Kantenobergrenze. In Fine-Tuning
und eingefrorener Inferenz sind solche Änderungen gesperrt. Der
Einbau erhöht die nötige obere Grenze für eingehende Gewichte
und übernimmt die neuen Kanten in die Struktur des folgenden
Trainingsbatches und des Trainingsarchivs.

Der Umbau erhält laufende synaptische Spuren, Schreibdepression und
Rezeptorzustände, wenn Synapsen-ID, Endpunkt-IDs und Signalrolle gleich sind.
Neue Kontakte starten mit null Kurzzeitzustand. Der interne
Schrittzähler startet nach dem Umbau neu. Replay-Punkte der alten
Topologie behalten ihren Geltungsbereich für die alte Ausführung.
Explizite Resets löschen die entsprechenden Zustände weiterhin.
[Laufzeitprüfung](../../tests/iterative_execution.rs)

~~~bash
cargo test --locked --release --features development --test continuous_formation
cargo test --locked --release --test iterative_execution
~~~

Die [Lean-Erweiterung](https://github.com/SirGator/NERVA_Math/blob/32e0ce95f0d4d8ee1abbd0a0f2535329139536e3/src/NERVA/Development/EdgeInsertion.lean)
charakterisiert, wann ein gerichteter Weg durch genau eine
neu hinzugefügte Kante möglich wird. Für eine zuvor unerreichbare
Zuordnung muss jeder verbleibende Weg diese Kante verwenden.
Der Satz trifft eine Aussage über die Graphstruktur.

## Offene Hypothesen der nächsten Phase

| ID | Zu prüfende Frage |
|---|---|
| H103 | Fördern gemeinsame Regionenmechanismen funktionale Spezialisierung? |
| H104 | Schafft lokale oder gradientengestützte Synaptogenese neue wirksame Pfade zwischen bestehenden Neuronen? |
| H105 | Verbessert regionsübergreifende Plastizität die Informationsverteilung? |
| H106 | Verbessert adaptive Verarbeitungstiefe die Signalnutzung bei gleichem Rechenbudget? |
| H107 | Verbessern Hemmung und Homöostase die kontextabhängige Auswahl bei dominanten Ausgängen? |
| H108 | Benötigt hochplastische Entwicklung weniger Daten als eine feste Topologie? |
| H109 | Erhält Konsolidierung Fähigkeiten nach strukturellen Eingriffen? |
| H110 | Tragen dieselben Plastizitätsmechanismen in beiden Modellen zum Aufgabenlernen bei? |
| H111 | Kann Sensory Token mit sensorischen Erfahrungen verknüpfen? |
| H112 | Verbessern multimodale Erfahrungen den Transfer auf neue abstrakte Begriffe? |
| H113 | Bilden sich funktionale Spezialisierungen durch lokale Wechselwirkungen? |
| H114 | Erhält die gemeinsame Architektur bei einer Million Zellen ihre gemessenen Eigenschaften? |
| H115 | Ermöglichen unterschiedliche Plastizitätsprofile eine Spezialisierung auf derselben neuronalen Grundlage? |

### Gemeinsame Startverbindungen von Regionen

[framework::contacts::sample_contacts](../../src/framework/contacts.rs)
zieht bei festem Budget verschiedene gerichtete Verbindungen zwischen
zwei Mengen stabiler Neuron-IDs. Dafür eignen sich unter anderem die
Geburtslisten bestehender Regionen, sensorische und motorische
Zellgruppen oder beliebige Teilmengen des Graphen. Auch überlappende
Mengen und Verbindungen innerhalb einer Region sind möglich. Eine
Selbstkante ist ausgeschlossen.

Je nach gewählter Richtung unterscheiden sich die Kontaktzahlen pro
Quelle oder pro Ziel um höchstens eins. Das jeweils andere Ende
wird ohne Zurücklegen innerhalb der Zeile ausgewählt. Unterschiedliche
Projektionen können sich einzelne Kontakte teilen. Bei der Anlage
mehrerer Projektionen prüft der Aufrufer ihre gemeinsame Topologie.
Die Konstruktion braucht Platz proportional zu den Populationsgrößen.
Das Fundament bleibt der bestehende Graph mit seinen gewöhnlichen
Synapsen. H104 behandelt die spätere Neubildung aus laufender Aktivität.

~~~bash
cargo test --locked --release --lib framework::contacts
~~~

## Direkte Ports und gemeinsame Synaptogenese

`ports::TokenPorts` bindet eine geordnete Liste von Eingangs- und Ausgangs-IDs. Die Gruppen sind disjunkt und pro Token ist jeweils eine eigene Zelle reserviert. Für das Ereignismodell liest `read_spike_traces` die abgeklungene Aktivität am Beobachtungszeitpunkt. Für die kontinuierliche Rechnung bleiben die aktuellen Aktivitätszeilen maßgeblich. Dadurch teilen beide Ausführungsarten den Vertrag für die Identitäten und behalten ihre jeweiligen Zeitskalen.

`development::SpikeFormation` liest aus dem tatsächlichen Ereignisgraphen. `sample` verbindet zwei aufeinanderfolgende Messungen zu einer lokalen Beobachtung. `end_recording` trennt unabhängige Episoden und bewahrt die gesammelten Statistiken. Die Zentrierung bezieht sich auf alle gültigen Übergänge. `clear_window` verwirft auch die Statistik. Die Kandidaten, die Aktualisierung der Kovarianz, die Auswahlkontrollen und die Kontaktvorschläge verwenden denselben Code wie `ActivityFormation`. Die Vorbedingung für die Stichprobe ist eine bis zum Messzeitpunkt abgearbeitete Ereigniswarteschlange. Der Beobachter führt selbst keine Simulation aus.

Acht Episoden mit unveränderten Zell-IDs prüfen die Gleichheit der Vorschläge, wenn der kontinuierlichen Auswertung genau die gemessenen Spike-Spuren vorliegen. Eine tonisch aktive Quelle, eine entfernte Quelle, bereits existierende Kanten, ein rückläufiger Zeitstempel und eine entfernte Zelle sind gesonderte Kontrollen. Das prüft die gemeinsame Regel bei gleichen Stichproben. Ein Aufgabenvorteil und identische Trajektorien beider Ausführungen folgen daraus nicht.

~~~bash
cargo test --locked --release --features development --test continuous_formation --test spike_formation
~~~

## Auswahl neu entstehender Kontakte

`ActivityFormation` und `SpikeFormation` sammeln dieselben lokalen
Momente. Für jedes Kandidatenpaar zählen der Betrag der früheren
Quellaktivität und der Betrag der späteren Zielaktivität. Die Schätzung
benötigt neben dem bisherigen Speicher einen weiteren f64-Wert pro
Kandidat und einen pro Ziel. Es wird keine Eingabefolge gespeichert.
Die Betriebsgraphen ohne Entwicklungsbeobachter bleiben unverändert.

`FormationSelection::Covariance` bleibt die Voreinstellung. Für
`Correlation` und `WeightedCovariance` gelten derselbe positive
Mindestwert der Kovarianz, dieselben geometrischen Grenzen und höchstens
ein neuer Kontakt pro Empfänger und Runde. Der Rangwert wechselt zur
Korrelation bzw. dem Produkt aus Kovarianz und Korrelation. Der
gemeinsame Faktor der Stichprobenzahl kann beim Vergleich entfallen.
Konstante Endpunkte haben keine definierte Korrelation und erhalten
für diese Rangfolgen den Wert null. Bei separater Zentrierung werden
alle drei zentrierten Summen innerhalb der Aufzeichnungen gebildet und
gemeinsam über die Aufzeichnungen addiert.

Die [kontinuierliche Prüfung](../../tests/continuous_formation.rs)
unterscheidet ein regelmäßig passendes Signal von einem einzelnen
höheren Ausschlag und kontrolliert die Schwelle. Der [Spiketest](../../tests/spike_formation.rs)
fordert bei gleichen Beobachtungen die gleichen Messwerte und
Kontaktvorschläge in beiden Laufzeiten. Der Nutzen der Rangfolge für
eine Aufgabe ist damit weiterhin eine empirische Frage.

## Welche erregenden und hemmenden Kontakte ergänzen sich?

[PairingRule](../../src/development/local_pairing.rs) wertet die frühere
Aktivität x einer möglichen Quelle zusammen mit zwei lokalen Reaktionen
derselben Empfängerzelle aus. Das Signal r ist die spätere minus die
frühere Reaktion. Bei zentrierter Auswertung ist der positive Rangwert
p Cov(x,r)/√(Var(x)+ε) mit festem Quellvorzeichen p. Wenn eine Zelle
bei einem Reiz stärker als bei der nachfolgenden Paarung antwortet,
kann eine aktive hemmende Quelle einen positiven Wert erhalten. Das
Verfahren braucht keine Vorgabe der Zahl hemmender Kontakte. Es
braucht ein informatives lokales Signal. Ein von außen gelieferter
Paarungsreiz bleibt eine Form der Anleitung.

[PairingRule::select_complementary](../../src/development/complementary.rs)
wählt an einer Empfängerzelle mehrere Kontakte aus einem gemeinsamen
Fenster. Nach jeder gewählten Quelle u wird deren geschätzter Anteil
aus dem Signal für die nächste Wahl abgezogen.

    r ← r − λ Cov(u,r)/(Var(u)+ε) · (u − Mittel(u))

Der Schätzer verwendet [LocalResponse](../../src/development/local_response.rs).
Bei λ = 0 erhält man die bisherige zentrierte Rangfolge ohne Zurücklegen.
Bei λ > 0 kann eine bisher nachrangige Quelle mit ergänzender Aktivität
eine fast gleichartige Quelle verdrängen. Die
[mathematische Rechnung](https://github.com/SirGator/NERVA_Math/blob/9759804/src/NERVA/Development/LocalResidual.lean)
gilt für die Schätzung im selben Fenster. Sie garantiert keinen bestimmten
Effekt beim Einbau der gewählten Synapsen in den rekurrenten Graphen.

Der Aufrufer liefert nur zulässige, noch fehlende Quellen mit stabilen
IDs und kümmert sich um den Einbau. Im Gegensatz zur laufenden Schätzung
einzelner Kontakte braucht diese Variante die Aktivität aller lokalen
Kandidaten während eines begrenzten Trainingsfensters. Für P Kandidaten,
L Beobachtungen und B gewünschte Kontakte braucht die Eingabe O(P L)
Werte, die vorläufige Auswahl O(P + L) zusätzlichen Speicher und bis zu
O(B P L) Arbeit für die Bewertungen. Die Prüfung eindeutiger IDs
benötigt O(P log P) Arbeit. Für die spätere Ausführung wird weder das
Fenster noch ein Hilfsmodell benötigt.

### Bezug zu den Versuchen

* [Neutrale Schaltung](local-circuit.md) mit Paarungsreiz sowie
  [lokale Regulation](local-window.md) ohne vorgegebene Antwort.
  Die Experimente isolieren verschiedene Bedingungen für die Entstehung
  beider Kontaktarten. Bei [schwankenden Reizstärken](local-amplitude.md)
  löst die beidseitige Regel mit weicher Übertragung die gesamte
  Trennaufgabe auf mindestens 37 von 40 Graphen je Verteilung.
* [Sensory](https://github.com/SirGator/NERVA_Modell/blob/845acfc/research/token_ports/refinement-residual.md)
  bildet mehrere Kontakte nach 64 Bild-Zeichen-Paaren. Die ursprüngliche
  Versuchsimplementierung mit λ = 1/16 löste 716 von 960 Bildern in
  allen vier Zuordnungen, verglichen mit 578 bei λ = 0.
* [Token](https://github.com/SirGator/Nerva-Token/blob/a9c8618/docs/benchmarks/direct-local-delay.md)
  bildete bisher jeweils einen Kontakt mit anschließender Übung.
  In der [gemeinsamen Auswahl](https://github.com/SirGator/Nerva-Token/blob/504844a/docs/benchmarks/direct-local-complementary.md)
  mit 16 Kontakten gewinnt der teilweise Abzug 239 Antworten von
  10.240 gegenüber demselben Einbau ohne Abzug. Die vorher geforderten
  512 bleiben aus. Die Identität der hemmenden Quellen ist in beiden
  Modellen relevant.

### Wann wird eine hemmende Quelle erstmals zulässig?

Die [Bedingung in Lean](https://github.com/SirGator/NERVA_Math/blob/cd9c9b1/docs/complementary.md)
und der Test `inhibitory_source_crosses_threshold_at_the_proved_gain`
verwenden dieselben vier Beobachtungen. Eine erregende Quelle u und
eine hemmende Quelle v reagieren teilweise gemeinsam. Die Kovarianz
von v mit der Antwortdifferenz r ist zunächst leicht positiv. Damit
bleibt der Beitrag der hemmenden Quelle unter der Schwelle. Schon
ein Abzug von 1/16 der Schätzung aus u ändert das Vorzeichen. Bei
zwei freien Plätzen bilden sich in diesem Beispiel beide Kontakte.
Es gibt keine Mindestquote für hemmende Quellen.

Die [erneute Anwendung in Sensory](https://github.com/SirGator/NERVA_Modell/blob/c18682c/research/token_ports/refinement-residual-sources.md)
reproduziert die archivierten Entscheidungen und Kontakte der ersten
Versuchsreihe. Auf 20 weiteren Grundgraphen gelingen 776 von 960 Bildern.
Die Ersetzung neu gewachsener hemmender Quellen durch ähnlich aktive
Zellen reduziert die Zahl im Mittel auf 588,5.

~~~sh
cargo test --release --locked --features development --lib local_pairing
~~~

### Was bewirken unterschiedliche Vorgeschichten beim Lernen?

In [kontrolliert gekreuzten Farbversuchen](https://github.com/SirGator/Nerva-Token/blob/466e1fa/docs/benchmarks/direct-local-imprint.md)
tragen sowohl die Wahl der Kontaktquellen als auch die Entwicklung
der Gewichte und Zellströme zum Vorteil fortlaufender Ausbildung bei.
Bei gleichem Vorzeichen, gleichem Empfänger und gleichem Zeitpunkt
erreicht die zufällige Wahl 1.952 von 10.240 Folgen gegenüber 9.636
bei lokaler Wahl. Die Polaritäten sind in beiden Fällen vorgegeben.

Die lokale Zentrierung entfernt konstante Unterschiede im gesamten
Fenster. Sie entfernt keinen Versatz zwischen zwei Teilgruppen.
Der [Satz für gemischte Beobachtungen](https://github.com/SirGator/NERVA_Math/blob/cd0a5a5/docs/exposure.md)
gibt die genaue Bedingung, unter der das gemeinsame Fenster eine
hemmende Quelle zulässt. Der Test
`pooling_can_reverse_source_eligibility_even_with_positive_evidence_in_both_groups`
prüft am realen Code beide Gruppen und alle 24 Anordnungen der vier
Messpaare. Die lokale Regel bleibt unverändert.

Die [Überprüfung an 6.720 neu gebildeten Kontakten](https://github.com/SirGator/Nerva-Token/blob/2171fbb/docs/benchmarks/direct-local-exposure.md)
ergab nur zwei Fälle mit Wechsel des Vorzeichens. Viel häufiger
veränderte die gemeinsame Zentrierung die Rangfolge mehrerer
zulässiger Quellen. Für kontrollierte Versuche kann
`CenteredPairing::within_groups` die Statistiken zweier disjunkter
Beobachtungsfenster desselben Kontakts kombinieren. Die Produktsumme enthält nur die Beiträge innerhalb der beiden Gruppen. Für
die Quellenergie ist wählbar, ob die Mittelwertdifferenz erhalten
bleibt. Es werden nur die beiden bestehenden Akkumulatoren benötigt.
Im normalen Lernpfad bleibt die gemeinsame Zentrierung unverändert.

### Wie viel der Abweichung bleibt bei der Plastizität?

Mit [evidence_with_level](../../src/development/local_pairing.rs)
kann jeder Kontakt einen Anteil des Produkts der lokalen Mittelwerte
behalten. Das beeinflusst zugleich die Orientierung der Kovarianz und
die Energie der Quelle im Nenner des Updates. Die [Lean-Rechnung](https://github.com/SirGator/NERVA_Math/blob/e220bac/docs/update-level.md)
zeigt, warum eine positive mittlere Abweichung allein die Richtung
des Effekts nicht festlegt. Einen Test mit beiden Polaritäten enthält
das Modul der lokalen Regel.

* Bei [Sensory](https://github.com/SirGator/NERVA_Modell/blob/07aaa9a/research/token_ports/refinement-update.md)
  bringt der kleine Zusatz beim weiteren Üben drei zusätzliche
  vollständige Antworten von 1.920. Der Versuchsplan verlangte mehr.
  Die [spätere Antwort einer verbundenen Zelle](https://github.com/SirGator/NERVA_Modell/blob/81ef5a4/research/token_ports/refinement-neighbor.md)
  enthält bei der Ausgabe ein aufschlussreiches lokales Lernsignal.
  Eine Verschiebung dieser Antwort um ein Bild kostet fast alle
  vollständigen Benennungen. Die Zuordnung der Portpaare ist vorgegeben.
* Beim [direkten Tokenmodell](https://github.com/SirGator/Nerva-Token/blob/f3c84b5/docs/benchmarks/direct-local-credit.md)
  erhöht die lokale Auswahl vor dem gemeinsamen Training die mittlere
  Wahrscheinlichkeit gültiger Sätze nach 256 Epochen von 47,10 auf
  68,48 Prozent. Nach Zurücksetzen der erlernten Gewichte und
  Grundströme vor dem gemeinsamen Training liegen die entsprechenden
  Werte bei 44,75 und 53,10 Prozent. Der Versuch mit 21 Wörtern
  trennt die Quelle von Zeitpunkt und Vorzeichen eines Kontakts.
  Das isolierte Vertauschen der hemmenden Quellen vor dem Training
  verfehlt das Kriterium. Eine Sperre nach dem Training beantwortet
  eine andere Frage.
* In der [Sensorik](https://github.com/SirGator/NERVA_Modell/blob/03e81c0/research/token_ports/refinement-order-light.md)
  gingen beim Sperren der neu entstandenen Hemmung im aktuellen
  Bild 565 von 7.680 vollständig gelösten Positionen verloren.
  Das Muster hing von der Beleuchtung ab. Die Prüfung hielt für
  jede Intervention die gesamte Vorgeschichte des Netzes fest.

### Wie viel kann eine Synapse in kurzer Folge abgeben?

Der [Freisetzungszustand](../../src/core/short_term.rs) ist pro
Kontakt gespeichert. Wenn die Ressource bei jeder Abgabe vollständig
verbraucht wird, bestimmt der letzte Abstand d die folgende Abgabe
durch 1 − exp(−d/τ). Zusätzliche Impulse schwächen die Einzelabgabe.
Die Summe kann steigen. Die [Schranke in Lean](https://github.com/SirGator/NERVA_Math/blob/ba5ed45/docs/release-recovery.md)
umfasst auch veränderliche Nutzung einschließlich Fazilitation.
In einem Zeitabschnitt ist die Summe der Freisetzungen zuzüglich
der letzten Restressource höchstens die Anfangsressource plus
Dauer geteilt durch τ. Die beiden Rust-Tests im Modul prüfen die
Teilungsidentität und das Budget mit den gerundeten Zuständen.
Die experimentelle Schnittstelle bleibt getrennt von der iterativen
Token-Ausführung mit ihren eigenen Takt- und Spurenregeln.

~~~sh
cargo test --release --locked --lib core::short_term
~~~
