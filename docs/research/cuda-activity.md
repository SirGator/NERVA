# Kontinuierliche Aktivitätsfolgen auf der GPU

`CudaCompute::record_activity` übernimmt aus einer vorhandenen
`IterativeExecution` die Zeilen der Zellen und Synapsen, Polarität,
trainierten Gewichte, lokale Biaswerte und Zeitfaktoren. Es verarbeitet
mehrere gleich lange, unabhängige Folgen ab Ruhe. Eine feste Neuronen-ID
liefert den Reiz einer Periode. Auch Zeiträume ohne Reiz sind zulässig.
Die Beobachtung liest nach jeder Periode die Aktivitäten der gewünschten
Zellen. Auf dem Host bleiben der ursprüngliche Graph und sein laufender
Zustand unverändert.

Unterstützt werden FP32-Kanten mit erregendem oder hemmendem Vorzeichen,
Tanh mit optionaler `UpdateGate`-Regel, Routing mit festem Bias b und
Faktor g sowie unmittelbare
aktivitätsabhängige Freigaben ohne zusätzliche Schreibdämpfung.
Die Übertragung einer Quelle ist x · sigmoid(b + g x). Im Rückwärtslauf
ist ihre Ableitung σ · (1 + g x (1 − σ)) mit σ = sigmoid(b + g x).
Bei `RoutingConfig::sparse` setzt der gemeinsame Quellfilter die
Übertragung für σ unterhalb der festen Schwelle auf null. Auf diesem
Zweig entfallen die Beiträge der Übertragung zu den Ableitungen nach
Quelle, Gewicht und Spur. Bei Gleichheit bleibt die Übertragung aktiv.
Genau am Umschaltpunkt wird die Ableitung des gewählten Zweigs genutzt.
Die nackte Zellaktivität steuert weiterhin die Schreibereignisse.
Die Oja-Regel nutzt dagegen die tatsächlich übertragene Stärke.
`RoutingConfig::soft` entspricht der Schwelle null. Zielabhängige
Faktoren und eine Obergrenze aktiver Kanten je Ziel bleiben ausgeschlossen.
Die Berechnung verwendet
den [gemeinsamen CUDA-Backendcode](../../src/compute/cuda.rs) mit
[den Aktivitätskernen](../../src/compute/cuda/activity.cu).
Lernziel, Auswahl der Beobachtungszellen und Optimierung liegen beim
aufrufenden Modell. Das Verfahren ist auf unabhängige Trainingsfolgen
ausgerichtet. Für fortgesetzte Inferenz mit laufendem
Zustand stehen die iterative Laufzeit und der unten beschriebene
CUDA-Strom zur Verfügung.

## Zustandsabhängiger Zellübergang

Bei aktivierter [Zellregel](../../src/core/continuous.rs) entscheidet
jede Zelle lokal, wie stark die vorherige Aktivität x erhalten bleibt.
Mit dem summierten synaptischen und externen Strom z, Eigenrückkopplung
m und intrinsischem Bias b gilt

~~~text
u = sigmoid(r x + a z + c)
v = tanh(m x + z + b)
y = (1 − u) x + u v
~~~

Die drei Koeffizienten r, a und c sind gemeinsam trainierbar. Der
synaptische Schreibvorgang folgt weiterhin seinem eigenen Detektor.
Für den ankommenden Gradienten d nach Einbezug der Spuränderungen
setzt der Rückwärtslauf

~~~text
q  = d u (1 − v²)
s  = d (v − x) u (1 − u)
dx = d (1 − u) + q m + s r
dz = q + s a
(db, dm)     = (q, q x)
(dr, da, dc) = (s x, s z, s)
~~~

`CudaActivityGradient.update_gate` summiert diese drei Beiträge über
alle Zellen, Schritte und Folgen. Dafür fallen je Zelle und Folge
T+1 zusätzliche FP32-Stromwerte und drei Summen an. Beim Rücklauf
wird der jeweils konsumierte Stromplatz für dx wiederverwendet.
Die CPU-Methode `IterativeExecution::tick_with_currents` gibt dieselben
Eingangsgrößen in Zeilenreihenfolge aus. Die Aufzeichnung bleibt beim
Aufrufer. Der laufende Inferenzstrom speichert keine Historie.

Die [numerische Prüfung](../../tests/cuda_activity.rs) verwendet drei
unabhängige Folgen zu 32 Schritten mit aktiven synaptischen Spuren und
einer hemmenden Zelle. Gegen zentrale Differenzen in FP64 bei gleichen
Freigabeentscheidungen lagen alle 18 Ableitungen auf der RTX 3060
höchstens 1,05 · 10⁻⁷ auseinander. Geprüft wurden Gruppenbreiten
1, 8 und 32. Das ist eine Funktionsprüfung für diese Konfiguration.

## Ablauf

Pro Zeitschritt sammelt eine Gruppe aus einem oder mehreren Threads je
Zelle die eingehenden Beiträge in stabiler Kantenreihenfolge. Der erste
Thread aktualisiert Zelle und Freigabe.
Anschließend aktualisiert ein Thread je Synapse die Spur. Nur die
ausgewählten Beobachtungen müssen für die Verlustberechnung vom Gerät
gelesen werden. Die Methoden `states`, `release_origins` und
`terminal_traces` erlauben zusätzliche diagnostische Kopien.

Der Rückwärtslauf erhält die Gradienten nach den beobachteten
Aktivitäten. Die diskreten Freigabezeitpunkte bleiben dabei konstant.
Je Freigabe werden die Gradienten auf den damaligen Quellzustand und
den aktuellen Empfänger verteilt. Getrennte Schleifen über eingehende
und ausgehende Kanten vermeiden konkurrierende Schreibzugriffe.
Gradienten für Synapsen, Bias und Gedächtnisfaktoren werden in
Probenreihenfolge auf dem Host aufsummiert.

Für T Schritte, E Kanten je Graph, B parallele Folgen und
s = ⌊√T⌋ liegen B · E · (⌊T/s⌋ + s) FP32-Spurwerte auf dem Gerät.
Die Zwischenwerte eines Blocks entstehen im Rückwärtslauf mit
demselben Schreibkern aus den gespeicherten Zuständen und Freigaben.
Zellaktivitäten, Freigabeindizes und Zellgradienten benötigen zusätzlich
je B · (T+1) · N Einträge. Graph, Kantenindizes, Gradienten und
Arbeitsfelder kommen hinzu. Diese Rechnung ist keine Messung des
gesamten Videospeicherbedarfs.

## Prüfung auf einer RTX 3060

```sh
cargo test --locked --release --test cuda_activity --features cuda,training,tensor \
  -- --ignored --nocapture
```

Der [Vergleich](../../tests/cuda_activity.rs) verwendet einen rekurrenten
Graphen aus vier Zellen mit nicht aufeinanderfolgenden IDs und sieben
Kanten beider Vorzeichen. Zwei parallele Folgen dauern je 1, 9, 16, 20,
35 und 88 Schritte. Alle beobachteten Freigabezeitpunkte und ihre
Ursprünge stimmen mit der CPU überein. Die größte absolute Abweichung
bei den Zellaktivitäten der Referenz (b = 0, g = 0,5) beträgt 1,2 · 10⁻⁷ und bei den letzten
Synapsenspuren 6 · 10⁻⁸. Die 15 Ableitungen pro Versuch weichen höchstens
0,000461 von zentrierten finiten Differenzen auf der CPU ab. Störungen,
die das Freigabemuster ändern, werden verkleinert. Grenzfälle direkt
an diskreten Entscheidungen bleiben ausgenommen.

Bei b = −0,4 und g = 5 ließ sich im ersten Versuch eine Kante bei
88 Schritten erst mit einer Störung von 0,00003 auf beiden Seiten
mit gleichen Freigaben auswerten. Die Differenz zur FP32-Ableitung
betrug dabei 0,0021. Für diesen Fall, die Referenz und b = 0,7 mit
g = −1,5 wertet der Test die Zell- und Spurfolge zusätzlich in FP64
mit den aufgezeichneten Freigaben aus. Die größte Abweichung zur
zentrierten Differenz bei 10⁻⁶ beträgt 4,6 · 10⁻⁷ über 270 Ableitungen.
Das prüft genau den vom Rückwärtslauf differenzierten stetigen Teil.
Die alte FP32-Prüfung der Referenz läuft unverändert weiter.
Über alle drei Varianten beträgt die maximale Abweichung zur
CPU 1,5 · 10⁻⁷ bei den Zellen und 1,2 · 10⁻⁷ bei den Spuren.
Aus diesem kleinen Test folgt keine Garantie für identische Verläufe in großen Graphen.

## Fortlaufende Inferenz

`CudaCompute::activity_stream` startet eine unabhängige Folge ab Ruhe.
Jeder Aufruf von `tick` setzt Zellaktivitäten, Detektoren und Synapsen
auf dem Gerät fort. `observe` liest die Ausgabeneuronen und bewegt die
Zeit nicht. `reset` löscht nur den kurzfristigen Zustand. Die
Trainingsaufzeichnung und der Live-Pfad verwenden dieselben Funktionen
für Übertragung, Zellübergang, Freigabe und Spuränderung. Im Live-Pfad
bleibt pro Quelle der Wert bei ihrer letzten Freigabe erhalten. Damit
entfällt der Rückgriff auf frühere Zeilen der Trainingsaufzeichnung.

Der [Stream](../../src/compute/cuda/activity/stream.rs) belegt für
N Neuronen, E Kanten und V beobachtete Zellen dauerhaft
4 · (10 N + 6 E + V + 20) Bytes in Gerätearrays zuzüglich 12 Bytes
bei aktivierter `UpdateGate`-Regel. Darin enthalten sind
auch die Graphindizes, Parameter und Arbeitsfelder. Treiberkontext,
Programmcode, reservierte Allokatorblöcke und CPU-Speicher sind
ausgenommen. Die Laufzeit behält keine Liste der Eingaben oder Ausgaben.

Auf dem Testgraphen mit vier Ausgaben sind das 424 Bytes
einschließlich der drei Routingwerte. Im
4.096-Schritte-Vergleich stimmen die Aktivitätsvektoren der
Trainingstrajektorie und des Live-Pfads auf derselben GPU exakt
überein. Nach Neustart liefert ein Durchlauf ohne Zwischenablesungen
denselben Endwert. Diese Gleichheit betrifft die geprüfte Eingabefolge.

## Lokales Lernen aus derselben Trajektorie

`CudaCompute::record_activity_with_oja` berechnet zusätzlich für jede Kante
die Summe der lokalen Oja-Beiträge auf der GPU. Für die Aktivität x
der Quelle vor dem Übergang, die Aktivität y des Ziels danach, die
Polarität p und den anfänglichen Gewichtsbetrag w lautet der Beitrag

```text
sigmoid(b + g x) · y · (p x − w y).
```

Der Kernel summiert in FP64 erst alle Schritte einer Folge und dann die
nächste Folge. Für B Folgen, T Schritte und E Synapsen werden E Summen
zurückübertragen. Der vorhandene CPU-Optimierer berücksichtigt die
Plastizität der jeweiligen Verbindung und mittelt über B · T Übergänge.
Die Gewichte bleiben während der Aufzeichnung konstant. Neue
Verbindungen können anschließend über `ActivityFormation::observe_batch`
aus den Aktivitäten in der Reihenfolge Zeit, Folge, Zelle entstehen.
Dieser optionale Schritt benötigt eine Kopie der Zellaktivitäten auf
dem Host. Jede Folge behält ihren eigenen Anfangszustand.

Der obige GPU-Test vergleicht auf zwei Folgen zu je zwölf Schritten
die lokale Änderung mit der CPU-Formel auf denselben Zellzuständen.
Die drei Referenzvarianten enthalten alle plastischen Kanten oder jeweils
eine eingefrorene erregende bzw. hemmende Kante. Zwei weitere Varianten
kombinieren je eine eingefrorene Kante mit verändertem Routing. Die resultierenden
FP32-Gewichte stimmen exakt überein. Mit und ohne lokale Summen liefert
der GPU-Rückwärtslauf identische Gradienten für alle drei Parametergruppen.

## Eingriff zwischen zwei Reizen

Für kontrollierte Experimente im selben laufenden Graphen stehen
zwei getrennte Eingriffe zur Verfügung. Beide lassen die physische
Schrittzahl, die Zellparameter und die Grundgewichte unverändert.

* `clear_synaptic_trace` löscht nur die kurzfristigen Kantenzustände.
  Zellen und lokale Detektoren behalten ihre Vorgeschichte. Die letzte
  Beobachtung bleibt unverändert. Spätere Schritte dürfen erneut schreiben.
* `reset_activity_keep_trace` löscht die Zellaktivitäten, die
  Beobachtung und die lokalen Zustände der Freigabedetektoren.
  Die synaptische Spur bleibt erhalten.

Beide Eingriffe zusammen liefern in der Testfolge nach 256 Schritten
und 16 weiteren Reizen die gleichen beobachteten Werte wie ein
unabhängiger Start mit diesen 16 Reizen. Jeder einzelne Eingriff ist
von der gemeinsamen Löschung unterscheidbar. Bei einem fehlgeschlagenen
Stream ist weiterhin ein vollständiges `reset` erforderlich.


## Parallele Produkte mit fester Summenreihenfolge

`with_activity_block_threads` wählt 32 bis 1.024 Threads pro Block.
`with_activity_row_lanes` wählt 1 bis 32 Threads pro Zelle. Beide
Einstellungen sind Zweierpotenzen und gelten nur für das jeweilige
Backend. Sie lassen sich auf Klonen desselben CUDA-Kontexts vergleichen.

Für 512 bis 40.000 gleichzeitig zu verarbeitende Zeilen und
durchschnittlich 16 bis 64 Kontakte je Zeile nutzt der Backend-Standard
128 Threads je Block. Bis 2.048 Zeilen oder ab 32 Kontakten pro Zeile
berechnen 16 Threads die Produkte einer Zelle, sonst acht. Die Zahl der
Zeilen ist die Zellzahl mal Batchgröße. Außerhalb dieses Bereichs gelten
weiterhin 1.024 Threads mit einem Thread je Zelle. Dies ist eine Heuristik
aus dem [Vergleich auf der RTX 3060](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/direct-launch.md),
deren Übertragbarkeit auf andere Geräte offen ist.

Eine explizite Vorgabe für einen der beiden Werte schaltet die Heuristik
ab. Dabei erhält der zweite Wert ohne eigene Vorgabe seinen ursprünglichen
Standard. Der Aufruf `with_activity_row_lanes(1)` stellt zum Beispiel
die bisherige Referenz für alle Größen her.

Jede Gruppe liegt vollständig innerhalb eines Warps. In jedem Abschnitt
berechnen ihre Threads die Kantenprodukte gleichzeitig. Ein Shuffle mit
gruppenlokaler Maske liefert die Produkte in der Reihenfolge des
Kantenindex zurück. Auch ein unvollständiger letzter Abschnitt nimmt
mit allen Gruppenmitgliedern teil. Die Summe enthält nur die gültigen
Produkte. Auf diese Weise bleiben Addition, Aktivitätsverlauf und die
davon abhängigen Freigaben direkt mit einem einzelnen Thread vergleichbar.

Der Rückwärtslauf nutzt dasselbe Verfahren für eingehende Beiträge und
für die Ableitungen am Quellneuron. Pro Kante ist ein einzelner Thread
für die Gewichts- und Spurenableitung zuständig. Nur der erste Thread
der Gruppe liest und schreibt die früheren Ableitungen derselben Zelle.
Das gilt auch, wenn der Ursprung der Freigabe genau einen Schritt
zurückliegt. Die initialen Ausgangsgradienten werden weiterhin mit
einem Thread je Zelle gesetzt.

Der Test `cuda_activity_block_override_is_local_and_preserves_partial_rows`
vergleicht alle 36 Kombinationen auf 67 Zellen mit leeren Zeilen und
bis zu 65 Kanten pro Zeile. Er vergleicht bitgenau die Aufzeichnung,
Freigaben, Endspuren, Gradienten und separat einen Inferenzstrom.


## Wiederverwendung des Graphen im Training

`CudaCompute::with_activity_index_reuse()` hält optional einen Satz
unveränderlicher Kantenindizes auf der GPU. Er umfasst Quellen, Ziele,
Gewichtssensitivitäten sowie die beiden Listen der eingehenden und
ausgehenden Kanten. Für N Zellen und E Synapsen sind das
`4 · (5E + 2(N+1))` Bytes. Bei einer Million Zellen und 16 Millionen
Synapsen entspricht dies 328.000.008 Bytes, deren Aufbau und Übertragung
bei jedem weiteren Treffer entfallen.

Eine neue Kantentabelle erhält eine eigene Identität. Kopien und
reine Gewichtsänderungen behalten sie. Der Vergleich hält die Identität
selbst am Leben, ohne die Hostdaten der Kantentabelle zu behalten.
Auch ein neu aufgebauter Graph gleicher Größe, gleicher Zell- und
Synapsen-IDs bekommt einen neuen Eintrag. Neue Gewichte, lokale
Zellparameter, Reize und Portzuordnungen werden immer frisch übertragen.
Der Index enthält keine Tokenfolge und keine Aktivierungen.

`activity_index_stats()` zählt erfolgreiche Erstübertragungen und
Wiederverwendungen. `clear_activity_index()` gibt die gehaltene Referenz
frei. Noch benötigte Aufzeichnungen behalten ihren eigenen Index bis
zum Ende ihres Rückwärtslaufs. Inferenzströme arbeiten separat und
benötigen nur den eingehenden Index. Der GPU-Test
`cuda_activity_only_reuses_immutable_indices_across_updates` vergleicht
diese Fälle bitgenau mit getrennten vollständigen Übertragungen.

## Viele unabhängige Folgen ohne Rückwärtslauf

`CudaCompute::observe_activity` liefert die Beobachtungen in derselben
Reihenfolge wie `record_activity(...).observations()`. Der Aufrufer
übergibt eine Liste von Reizen je Folge und die gemeinsamen Ausgabeports.
Die Auswertung verwendet denselben Zell- und Spurenübergang wie der
fortlaufende CUDA-Strom. Sie startet alle Folgen einmal aus Ruhe und
überträgt nach der letzten Periode die ausgewählten Aktivitäten gemeinsam.

Für B Folgen mit T Perioden, N Zellen, E Kanten und V festen Ausgängen
umfasst der dynamische Zustand `4 · B · (6N + E)` Bytes. Dazu kommen
der gemeinsame Graph, die Reizliste und die Ergebnistabelle. Die beiden
letzten benötigen zusammen `4 · B · T · (1 + V)` Bytes. Es gibt keine
Kopie der gesamten internen Trajektorie für die Differentiation.
Bei freier Generierung bleibt `activity_stream` die Schnittstelle für
einzelne Eingaben und eine sofortige Antwort, einschließlich der
Rückführung eines neu gewählten Tokens.

Der CUDA-Test prüft 17 Folgen mit unterschiedlichen Eingaben und einer
vollständig stillen Folge, vertauschten Ausgängen und fünf Schritten pro
Periode. Sowohl mit als auch ohne Schreibvorgänge entsprechen die
Ergebnisse der vollständigen Aufzeichnung und den einzeln ausgewerteten
Folgen. Die 36 Kombinationen der Block- und Gruppengrößen durchlaufen
zusätzlich diesen Auswertungspfad.

## Wiederholt vom gleichen Zustand fortsetzen

Für diagnostische Vergleiche kann `CudaActivityStream::point()` den
aktuellen Zustand auf dem Gerät festhalten. `restore_point` setzt
denselben Stream mit dieser Aktivität, den lokalen Freisetzungszuständen,
den synaptischen Spuren, der letzten Ausgabe und dem damaligen Takt fort.
Fremde Streams werden vor der ersten Kopie abgewiesen. Die Kopien laufen
auf demselben CUDA-Stream wie die Berechnung. Für N Zellen, M Kanten und
V beobachtete Ausgänge fallen je explizit behaltenem Punkt zusätzlich
4 × (4N + M + V) Bytes an. Zwei temporäre Zeilen werden beim nächsten
Schritt vollständig überschrieben und brauchen keine Sicherung.
Der normale Lauf erzeugt keine Punkte.

Der [CUDA-Test](../../tests/cuda_activity.rs) prüft in einer
100-Schritt-Fortsetzung jeden beobachteten Wert nach drei
Wiederherstellungen gegen die erste ununterbrochene Folge, einschließlich
Ruhe und gezielt ausgelassener Schreibvorgänge. Auch der Rücksprung zum
Anfang stimmt mit einem unabhängigen Stream überein.

Für die CPU bewahrt `IterativeExecution::continuous_tick_point` zusätzlich
zur vorhandenen Laufgrenze den Schrittzähler und die vorherige
Aktivitätszeile. Die vom Aufrufer geführten Eingabereize und
Freisetzungszustände sind bei einer Wiederherstellung ebenfalls auf
diesen Takt zu setzen. Die Punkte sind flüchtige Zustände für Messungen
innerhalb eines Prozesses.

## Numerische Prüfung der Übertragungsschwelle

Der [Test](../../tests/cuda_activity.rs) berechnet für alle 15
Parameter des kleinen Graphen zentrale Differenzen in FP64 bei
festen Freigabezeitpunkten. In 88 Schritten mit b = 0, g = 0,5
und Schwelle 0,52 beträgt der größte absolute Abstand zur
FP32-Ableitung 0,00001634 bei einer Ableitung von rund 2,919.
Die ungestörten Zustände von CPU und GPU weichen in diesem Lauf
um maximal 0,00000012 voneinander ab.

Um den Einfluss der fortlaufenden Rundung zu messen, addiert eine
zweite Rechnung den pro Schritt beobachteten Zustandsfehler auf
beiden Seiten der Differenz als dieselbe Konstante. Nur der
ungestörte Verlauf legt diese Korrekturen fest. Damit sinkt der
maximale Abstand auf 0,00000206. Der unkorrigierte Vergleich
bleibt mit kombinierter absoluter und relativer Grenze von jeweils
0,00001 erhalten. Der Vergleich am aufgezeichneten Verlauf und
alle ursprünglichen weichen Varianten behalten die absolute Grenze
0,00001. Eine abweichende Wahl am Umschaltpunkt kann in anderen
Netzen größere Abweichungen erzeugen.

## Aufnahmen mit unterschiedlichen Nutzlängen

Bei gemeinsamer GPU-Ausführung können kürzere Aufnahmen rechts
zusätzliche Zeitschritte bekommen. Selbst ohne äußeren Reiz können
dort Aktivität und synaptische Änderungen auftreten. Deshalb
unterscheidet die lokale Lernregel zwischen einer echten Pause
und dem ungenutzten Ende einer Aufnahme.

* `record_activity_with_oja_prefixes` erhält pro Aufnahme die Zahl
  der echten **Perioden**. Die lokale Summe und ihre Normierung
  berücksichtigen ausschließlich die zugehörigen neuronalen Takte.
* `ActivityFormation::observe_batch_prefixes` erhält pro Aufnahme die
  Zahl echter **Taktübergänge**. Der Anfangszustand belegt eine
  zusätzliche Zeile. Weder Mittelwerte noch Kovarianzen erhalten
  Beobachtungen außerhalb dieser Grenzen.
* Der Aufrufer muss auch die Ableitungen an zusätzlichen
  Beobachtungszeitpunkten auf null setzen. Die rechte Erweiterung
  ist nur für voneinander unabhängige Aufnahmen mit kausaler Dynamik
  geeignet. Der letzte Zustand einer verlängerten Aufnahme darf
  nicht als aktueller Zustand des kürzeren Stroms verwendet werden.

Der [CUDA-Test](../../tests/cuda_activity.rs) vergleicht eine und
drei Perioden, jeweils vier Takte, mit zwei separaten Aufnahmen.
Eine Pause in der zweiten Aufnahme zählt mit. Zusätzliche starke
Reize am Ende der ersten Aufnahme verändern bei voller Auswertung
die Gewichte, bleiben bei der begrenzten Auswertung innerhalb von
2 · 10⁻⁷ der getrennten Läufe. Der [Strukturtest](../../tests/continuous_formation.rs)
prüft getrennte Zentrierung, ungültige Längen und eine ungültige
Zahl ausschließlich im verworfenen Bereich. Eine abgewiesene
Aufnahme verändert den Zähler nicht.

~~~sh
cargo test --release --locked --features cuda,training,tensor,development \
  --test cuda_activity --test continuous_formation -- --include-ignored
~~~

### Reihenfolge der Rückwärtsrechnung

`CudaActivityTape::backward_groups` berechnet mehrere Teilsummen in
einem einzigen Rückwärtslauf. Eine Liste positiver Gruppengrößen muss
die Aufnahmen lückenlos und in ihrer bisherigen Reihenfolge abdecken.
Die Einträge zählen Aufnahmen. Die Reduktion der drei gemeinsamen
Zellkoeffizienten läuft zusätzlich über alle Zellen jeder Gruppe.
`backward` verwendet eine einzige Gruppe für die gesamte Aufnahme.

Im CUDA-Test erhalten vier Aufnahmen von 3, 3, 7 und 5 Perioden nach
ihrem wirklichen Ende beliebige weitere Reize mit Ableitung null.
Bei Aufteilung in die Gruppen 2, 1, 1 stimmen Gewichts-, Bias-,
Gedächtnis- und Zellregelgradienten exakt mit den drei einzelnen
Rückwärtsläufen überein. Das prüft eine konkrete Kombination aus
Graph, Hardware und Reizen. Die in FP64 gebildeten lokalen Oja-Summen
folgen einem eigenen Rechenweg.

Die [Erweiterung um den langsamen Zustand](cuda-slow-cell.md)
prüft das Zusammenspiel mit den bereits vorhandenen Zellfunktionen.

## Gemeinsam verarbeitete Synapsen in unabhängigen Folgen

`CudaCompute::with_activity_interleaved_edges()` aktiviert für eine
Trainingsaufzeichnung mit 8, 16, 32 oder 64 parallelen Folgen eine
alternative Anordnung der temporären Kantenwerte. `CudaActivityTape::interleaved_edges()`
zeigt an, ob sie verwendet wurde. Bei jeder anderen Anzahl oder einer
expliziten Wahl der Threads je Block beziehungsweise je Neuron gilt
die bisherige Anordnung. Ein Inferenzstrom bleibt unverändert.

Bei `B` parallelen Folgen wechselt der Index für Folge `b` und Kante
`k` von `b * E + k` zu `B * k + b`. Der CUDA-Kernel erhält den Exponenten
`s` mit `B = 2^s`. Null markiert die ursprüngliche Anordnung. Dieser Index gilt auch in der Wiederholung eines
Zeitblocks, bei der Ableitung nach der Synapsenspur und für die
Gewichtsgradienten. Der Speicherbedarf dieser Gerätefelder bleibt
gleich. Die Zahl der Threads für die Produkte einer Zeile hängt von
der Breite der Aufzeichnung ab.

| Parallele Folgen | Threads je Neuron und Folge | Zeilen je Block mit 128 Threads |
| ---: | ---: | ---: |
| 8 | 8 | 16 |
| 16 | 4 | 32 |
| 32 | 1 | 128 |
| 64 | 1 | 128 |

Jede Gruppe verarbeitet die Produkte in der Reihenfolge der Adjazenzliste.
Bei mehreren Threads übernimmt der erste die Summe in der ursprünglichen
Reihenfolge. Der letzte Block einer Zeile darf kürzer sein. Jede Gruppe
benutzt dafür eine eigene Maske. Auch bei einer Freigabe in nur einem
Teil der Folgen bleibt die Gruppe für das betreffende Neuron vollständig.

Bei den Zellaktivitäten, Freigabezeitpunkten und den dazugehörigen
Ableitungen gilt `B * i + b` für Neuron `i` und Folge `b` im selben
Zeitschritt. Lokale Oja-Beiträge werden weiterhin je Synapse in der
Reihenfolge Folge, Zeit summiert. Der langsame Zellzustand und die
Beobachtungen behalten ihre bisherige Anordnung.

Für die Abfrage der letzten Spuren und der Zellverläufe stellt die
CPU die öffentliche Reihenfolge jeder Zeitzeile wieder her. Der
zusätzliche Speicher reicht für eine einzige Zeitzeile einschließlich
aller Folgen.

Für die Gewichtsgradienten summiert ein GPU-Thread die Folgen einer
Synapse in ursprünglicher Reihenfolge, je Gruppe ab positivem Nullwert
in FP32. Eine Baumreduktion könnte durch andere Rundungen den späteren
Trainingsverlauf verändern. Nach dem letzten Rückwärtsschritt ist der
Puffer der Spurengradienten frei. In ihm haben alle Gruppensummen Platz,
weil jede Gruppe mindestens eine Folge enthält. Bei `m` Synapsen,
`B` Folgen und `G` Gruppen werden dafür `G` Endpositionen zu je vier
Bytes zur GPU und `4 · m · G` Bytes zur CPU übertragen. Zuvor waren es
`4 · m · B` Bytes zur CPU. Für 47.620 Synapsen, 64 Folgen und eine Gruppe
sinkt diese Rückübertragung von 12.190.720 auf 190.480 Bytes. Bei einer
Gruppe je Folge bleibt sie gleich. Andere Puffer und Übertragungen
sind in diesen Zahlen nicht enthalten. Die Schnittstellen der Modelle
brauchen keine Layoutkenntnis.

Der Test `cuda_activity_edge_interleaving_preserves_sample_order_and_group_boundaries`
vergleicht die vier unterstützten Breiten und jeweils eine Folge
weniger bzw. mehr, mit vier Kombinationen der beiden optionalen
Zellmechanismen und gesondert mit expliziter Wahl der Zeilenbreite.
Wir prüfen eine Gruppe, eine Gruppe je Folge, zwei ungleiche Gruppen
und vier Gruppen mit den Größen `1, 3, B − 5, 1`. Für gemischte
Präfixlängen stimmen die Bits der Zellzustände, Freigaben,
Endspuren, Ausgaben, lokal aktualisierten Gewichte und sämtlicher
Ableitungen mit der Referenz überein. Das prüft die gewählten
Beispielgraphen auf einer RTX 3060. Der
[Lean-Beweis zur fortlaufenden Berechnung](https://github.com/SirGator/NERVA_Math/blob/8c658f6/docs/interleaved.md)
beschreibt die Voraussetzungen für dieselbe Zustandsfolge bei
blockweiser Summation.

~~~sh
cargo test --locked --release --test cuda_activity --features cuda,training,tensor \
  -- --ignored --test-threads=1
~~~
