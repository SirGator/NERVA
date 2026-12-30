# NERVA – Framework-Entwicklungsplan

## 1. Zielarchitektur

NERVA Sensory (Wahrnehmung, Lernen und Handeln) und NERVA Token (generative
Sprachmodelle) bauen auf einem gemeinsamen Rust-Framework auf. Der gemeinsame
Netzwerkgraph verwaltet Neuronen, Synapsen, stabile Identitäten und Topologie.
Darauf arbeiten die ereignisbasierte und die iterative Runtime mit biologischer
und kontinuierlicher Dynamik. Das Framework bündelt lokale Lernregeln,
Gradiententraining, Neurogenese, Pruning, dynamisches Routing und Trainingsphasen.
CPU, Tensoroperationen und CUDA bilden die Compute-Ebene. **NERVA Math**
formalisiert in Lean die Dynamik, Stabilität und Skalierung.

Für Token ist eine skalierbare Alternative zur klassischen Transformer-Architektur
das langfristige Forschungsziel. Wiederverwendbare Neuronen, zyklische Verbindungen
und dynamische Topologieentwicklung im Training sind die zu untersuchenden
Mechanismen. Vergleichbare Modellqualität bei geringerem Parameter- oder
Rechenbedarf bleibt eine offene Hypothese.

## 2. Module und vorhandene Grundlagen

| Modul | Aufgabe | Grundlage im Framework |
| --- | --- | --- |
| `core` | Neuronen, Synapsen, Graph und Identitäten | Vorhanden |
| `core::dynamics` | Biologische Neuronenphysik | Vorhanden |
| `core::continuous` | Differenzierbare kontinuierliche Neuronen | Lokaler Vorwärts- und Rückwärtsschritt vorhanden |
| `framework::layered` | Schichtbasierter Netzwerkaufbau | Vorhanden |
| `runtime::simulation` | Ereignisbasierte Ausführung | Vorhanden |
| `runtime::iterative` | Iterative Ausführung | Vorhanden, kontinuierliche Dynamik integrieren |
| `runtime::iterative::routing` | Dynamische Signalwege | Vorhanden, erweitern |
| `runtime::iterative::halting` | Begrenzung der Iterationen | Vorhanden |
| `development` | Neurogenese, Strukturwachstum und Pruning | Vorhandene Regeln und Strukturpläne erweitern |
| `learning` | Lokale Lernregeln | Vorhanden |
| `training` | Globales Gradiententraining | Tape, Straight-Through-Referenz und Optimizer vorhanden |
| `training::phases` | Trainingsphasen | Scheduler-Grundlage vorhanden |
| `compute::tensor` | Tensorberechnungen | CPU-Referenz vorhanden, Operationen erweitern |
| `compute::cuda` | GPU-Berechnungen | Biologische und kontinuierliche Zellübergänge auf CUDA geprüft |
| `math` | Mathematische Hilfsfunktionen | Vorhanden |
| Normalisierung | RMSNorm und LayerNorm | CPU-Referenz mit affinen Parametern und Rückwärtsrechnung vorhanden |
| Attention | Allgemeine Kontextoperationen | CPU-Referenz für volle und kausale Attention mit Rückwärtsrechnung |
| Stochastik | Rauschen und Wahrscheinlichkeiten in der Token-Dynamik | Additives, reproduzierbares Rauschen mit trainierbarer Stärke vorhanden |

Der Token-Prototyp bindet das Framework bereits mit den Cargo-Features
`tensor` und `training` ein. Die Modulübersicht und die Roadmap unterscheiden
vorhandene Bausteine von der vollständigen Token-Kompatibilität.

## 3. Neuronenarchitektur

| Typ | Dynamik |
| --- | --- |
| N0 | Zustandsloses Neuron |
| N1 | Kontinuierliches Neuron mit Zustand |
| N2 | Neuron mit dynamischen Gates |
| N3 | Stochastisches Neuron |
| N4 | Neuron mit mehreren internen Zuständen |
| N5 | Biologisches Spiking-Neuron |

Das skalare kontinuierliche Grundmodell lautet

$$
h_i^{(t+1)} = phi_ileft(
alpha_i h_i^{(t)} + sum_j g_{ji}^{(t)} w_{ji} h_j^{(t)}
+ b_i + sigma_i epsilon_i

ight).
$$

| Symbol | Bedeutung |
| --- | --- |
| $h_i$ | Neuronale Aktivität |
| $alpha_i$ | Interner Zustandsfaktor |
| $g_{ji}^{(t)}$ | Dynamisches Gate |
| $w_{ji}$ | Synapsengewicht |
| $b_i$ | Bias |
| $sigma_i$ | Rauschstärke |
| $epsilon_i$ | Zufallskomponente |
| $phi_i$ | Aktivierungsfunktion |

Aus dem Grundmodell lassen sich Varianten durch Wahl der Parameter und
Aktivierungsfunktion ableiten. Mehrere interne Zustände erfordern eine
Erweiterung des Zustandsraums. Spiking-Dynamik bleibt als eigener Dynamiktyp
im gemeinsamen Graph verfügbar. Welche Typen sich für welche Aufgaben eignen,
wird mathematisch und experimentell untersucht.

## 4. Netzwerk und Topologie

Der Graph soll Vorwärts-, Seitwärts-, Rückwärts-, Skip- und Selbstverbindungen
unterstützen. Neuronen, Schichten und Blöcke können innerhalb einer Berechnung
mehrfach ausgeführt werden. Dieselbe Identität und dieselben Parameter werden
dabei über Iterationen wiederverwendet. Vorgesehen sind dynamisch aktivierte
Signalwege, feste oder variable Iterationstiefe, sparse und dichte Netze sowie
feste und wachsende Topologien.

## 5. Trainingsarchitektur

| Phase | Neurogenese | Strukturplastizität | Gewichtsplastizität | Routing |
| --- | --- | --- | --- | --- |
| Entwicklung | Aktiv | Strukturentwicklung | Hoch | Dynamisch |
| Konsolidierung | Aus | Stabilisierung | Aktiv | Dynamisch |
| Fine-Tuning | Aus | Feste Topologie | Gering | Dynamisch |
| Inferenz | Aus | Feste Topologie | Feste Gewichte | Dynamisch |

Die Phasen beschreiben das Konzept. Schwellwerte und Lernraten werden in
Experimenten bestimmt. Lokale Lernregeln und globales Gradiententraining
sollen kombinierbar sein. Welche Kombination für eine Aufgabe effizienter
ist, bleibt experimentell zu prüfen.

Die [lokale Oja-Regel](../src/training/local.rs) nutzt dieselben aufgezeichneten
Übergänge wie BPTT. Sie ändert plastische, amplitudentragende Synapsen anhand
der Quell- und Zielaktivität sowie des tatsächlich verwendeten Routing-Gates.
NERVA Token addiert die über die internen Schritte gemittelte lokale Änderung
zum globalen AdamW-Update und wendet anschließend die gemeinsamen
Gewichtsgrenzen an. Der Phasenplan kann die lokale Lernrate halbieren oder
das lokale Update abschalten.

## 6. Geplante Verzeichnisstruktur

Bestehende Module werden weiterverwendet. Die Struktur beschreibt die
angestrebte Aufteilung der Verantwortlichkeiten.

~~~text
NERVA/
├── src/
│   ├── core/
│   │   ├── neuron.rs
│   │   ├── synapse.rs
│   │   ├── network.rs
│   │   ├── dynamics.rs
│   │   ├── continuous.rs
│   │   ├── gated.rs
│   │   └── stochastic.rs
│   ├── framework/
│   │   ├── layered/
│   │   └── construction/
│   ├── runtime/
│   │   ├── simulation/
│   │   └── iterative/
│   │       ├── execution.rs
│   │       ├── routing.rs
│   │       ├── halting.rs
│   │       ├── state.rs
│   │       └── structure.rs
│   ├── compute/
│   │   ├── cpu/
│   │   ├── cuda/
│   │   └── tensor/
│   │       ├── aggregation.rs
│   │       ├── activation.rs
│   │       ├── normalization.rs
│   │       ├── attention.rs
│   │       └── kernels.rs
│   ├── training/
│   │   ├── gradients.rs
│   │   ├── optimizer.rs
│   │   ├── unrolling.rs
│   │   ├── reference.rs
│   │   ├── backward.rs
│   │   ├── phases.rs
│   │   └── checkpoint.rs
│   ├── development/
│   │   ├── neurogenesis
│   │   ├── pruning
│   │   ├── growth
│   │   └── structural_drive
│   ├── learning/
│   ├── config/
│   ├── math/
│   └── metrics/
├── tests/
├── examples/
└── Cargo.toml
~~~

## 7. Framework-Roadmap

| Paket | Ziel | Status |
| --- | --- | --- |
| F01 | Kontinuierlicher Neuronenkern | Erledigt |
| F02 | Integration in `IterativeExecution` | Kontinuierliche Ausführung auf dem gemeinsamen Graphen vorhanden |
| F03 | Parametervalidierung und Zustandsverwaltung | Validierung, Reset und Zustandserhalt bei Graphänderungen vorhanden |
| F04 | Exakte lokale Gradienten und BPTT | Kontinuierliche Gradienten über interne Schritte und optional ganze Token-Sequenzen geprüft |
| F05 | Trainierbare neuronale Parameter | Gemeinsame Zellparameter und individuelle Bias-Offsets im Token-Pfad trainierbar |
| F06 | Tensoroperationen und Normalisierung | RMSNorm und LayerNorm mit CPU-Gradienten im Token-Readout nutzbar |
| F07 | Attention und Positionsoperationen | Kausale Attention und RoPE in Token-Inferenz und Sequenz-BPTT |
| F08 | Erweiterte neuronale Dynamik und Gates | N2-Update-Gate und N4-Zweizustandsdynamik mit BPTT vorhanden |
| F09 | Stochastische Dynamik | N3 mit uniformem und gaußschem Rauschen, BPTT und Replay vorhanden |
| F10 | Dynamisches Routing und Neuronenwiederverwendung | Eingangsbudget, wiederholte Ausführung und variable Iterationstiefe im Token-Pfad geprüft |
| F11 | Gradientenbasierte Neurogenese | Gradientengetriebene Relaisgeburt per Strukturplan im Token-Training geprüft |
| F12 | Strukturplastizität und Pruning | Gemeinsamer Batch-Strukturplan für Wachstum und Pruning im Token-Pfad geprüft |
| F13 | Integration der Trainingsphasen | Entwicklung, Konsolidierung, Fine-Tuning und Inferenz im Token-Pfad geprüft |
| F14 | Mathematische Stabilitätsbedingungen | Lean-Schranken und CPU-Diagnose für kontinuierliche Tanh-Dynamik |
| F15 | Skalierungsfunktionen und Parameterkalibrierung | Parameter- und Kantenbudgets für zwei Token-Architekturen sowie stabilitätsbasierte Tanh-Kalibrierung geprüft |
| F16 | GPU-Tensor-Kernels | CUDA-Zellübergänge, dichte cuBLAS-Projektionen, Normalisierung und Attention mit Rückwärtsrechnung geprüft |
| F17 | Batching und parallele Ausführung | Parallele Token-Sequenzbatches mit geordneter Gradientenreduktion geprüft |
| F18 | Checkpoints und Modellexport | Versionierte Trainingsdateien und Inferenzexport mit Vokabular geprüft |
| F19 | Quantisierung und Inferenzoptimierung | INT8 für Token-Embedding und Readout, Inferenz ohne Schrittprotokoll |
| F20 | Benchmarks und Architekturvergleiche | SwiGLU-Vergleiche bei 1, 5 und 20 Mio. Parametern in Arbeit, Trainings- und Exportpfad bei 100 Mio. geprüft |

## 8. Mathematische Forschung und Skalierung

Langfristig soll sich ein Modell über $M(N,L,d,K,C,V)$ konfigurieren lassen.
Weitere Einstellungen sollen, soweit möglich, mathematisch abgeleitet und
experimentell kalibriert werden.

| Parameter | Bedeutung |
| --- | --- |
| $N$ | Neuronenanzahl |
| $L$ | Schichtenanzahl |
| $d$ | Durchschnittlicher Verbindungsgrad |
| $K$ | Interne Iterationen |
| $C$ | Kontextlänge |
| $V$ | Vokabulargröße |

Für einen Backbone mit einem Gewicht pro gerichteter Kante und vollständiger
Kantenauswertung je Iteration ergeben sich folgende theoretische Kosten.

| Größe | Rechnung | Beispiel mit $N=1\,000\,000$, $d=64$, $K=4$ |
| --- | --- | --- |
| Synapsengewichte | $Nd$ | 64.000.000 |
| Kantenauswertungen pro Durchlauf | $NdK$ | 256.000.000 |
| Gewichtsspeicher FP32 | $4Nd$ Byte | 256 MB |
| Gewichtsspeicher FP16 | $2Nd$ Byte | 128 MB |

MB sind dezimal angegeben. Attention, Embeddings, Routing-Metadaten,
Aktivierungen und Optimizer-Zustände kommen hinzu. Zu prüfen ist, ob
Neuronenwiederverwendung bei vergleichbarer Modellqualität Parameter und
Rechenaufwand spart.

### Regelverständnis, Zugriff und Wiedererlernen

Der [Forschungsauftrag](understanding-recovery-goal.md) untersucht, wann
übertragbare Regeln stabiler bleiben als einzelne gelernte Zuordnungen.
Im selben Graphen werden beide Fähigkeiten vor und nach weiterem Lernen
geprüft. Der Vergleich verfolgt einzelne Antworten und trennt Abrufhilfen,
technische Eingriffe und erneutes Lernen. Die erste Versuchsreihe nutzt
die vorhandenen Zellfunktionen von NERVA Token.

### Hemisphären und lernfähige Regulationsregionen

Der [Architektur-Forschungsauftrag](architecture-research-goal.md) untersucht
zunächst, wie die Aufteilung eines Kerns in 1, 2, 3, 4, 6, 8 oder 16
Bereiche den Erwerb neuer Fähigkeiten und den Erhalt früherer Regeln
beeinflusst. Ein zweiter Schwerpunkt ist die Frage, ob eine gelernte
Rückkopplung die Auswahl zwischen mehreren Positionen im richtigen
Moment verbessert. Für jede vorgeschlagene Region sind ein Vergleich
bei gleichem Budget und gezielte Eingriffe vorgesehen.

### Gewebearchitektur und selbständige Entwicklung

Der [Forschungsauftrag zum neuronalen Gewebe](tissue-research-goal.md)
trennt die innere Verschaltung einer Region von ihren Anschlüssen.
Schichten, dichte Zellgruppen, gemeinsame Verbindungswege und
Auffächerung mit anschließender Zusammenführung werden mit verteilten
Graphen verglichen. Eine zweite Reihe prüft, welche Gliederung sich aus
lokaler Erfahrung ergibt und ob sie zu einer bestimmten Leistung beiträgt.

### Baby-1 Handlungsregulation

Der Sensory-Langlauf kombiniert lokale Lernregeln mit dynamischer
Konkurrenz der Motorquoren und Rückmeldung über blockierte Bewegungen.
Der gepaarte Versuch mit zusätzlicher zellulärer Homöostase nutzt
[`LocalHomeostasis`](../src/learning/homeostasis.rs) an den 28 Motorneuronen.
Die Zellen regulieren ihren intrinsischen Strom anhand ihrer eigenen
Eingangs- und Feuerratenspuren. Der Rust-Test prüft die motorische
Populationsgrenze und das Wiederherstellen der Wartungsereignisse.
In der ersten gepaarten Modellminute stieg die Zahl linker
Motorquoren von 72 auf 134. Die Wiedereintritte in Positionszweierzyklen
sanken von 265 auf 127. Die Zahl sichtbarer Funktionsaufrufe war mit
422 beziehungsweise 421 ähnlich, mit einer starken Konzentration auf
`erase`. Die Funktionswiederverwendung wird im Stundenlauf geprüft.
[Versuchsprotokoll](https://github.com/SirGator/NERVA_Modell/blob/740abed/research/baby1_workbench/LONG_RUN.md#erste-modellminute-mit-zellulärer-homöostase)

Der frühere Paarlauf zur lokalen Latenzregulation erreichte den
Zehn-Minuten-Checkpoint. Bei Seed 90602 sank der Anteil der
Positionswechsel mit Wiedereintritt in einen Zweierzyklus von
72,6 auf 24,1 Prozent. Im regulierten Arm entfielen 4.129 von
4.171 sichtbaren Aufrufen auf `erase`. In beiden Armen blieb das
Textziel aus. Die Stundenläufe prüfen die spätere Wiederverwendung.
[Zehn-Minuten-Audit](https://github.com/SirGator/NERVA_Modell/blob/0d84c89/research/baby1_workbench/LONG_RUN.md#gemeinsamer-zehn-minuten-checkpoint)

## 9. Zuständigkeit von NERVA Token

Token verantwortet Tokenizer, Kontextfenster, Sprachmodellarchitektur,
Trainingsdaten, Token-Generierung und sprachspezifische Evaluierung.
Das Framework stellt die dazu benötigten allgemeinen neuronalen und
numerischen Operationen bereit.

## 10. Implementierungsstand ab F02

| Paket | Implementierung |
| --- | --- |
| F02 | `IterativeExecution::new_continuous` führt den [kontinuierlichen Kern](../src/core/continuous.rs) synchron über den gemeinsamen Graph aus. Zyklische Verbindungen lesen die Ausgaben des vorherigen Schritts. |
| F03 | Kontinuierliche Parameter und Übergänge werden auf endliche Werte geprüft. Reset setzt die Aktivität auf null. Bei neu aufgebauten Kanten bleibt die Aktivität überlebender Neuronen anhand ihrer Identität erhalten. |
| F04 | Die [Rückwärtsrechnung](../src/training/reference.rs) kombiniert lokale Ableitungen mit dem Routing- und Aggregationsgradienten über die aufgezeichneten Schritte. Finite Differenzen prüfen einen adaptiv gerouteten Zyklus. Token führt BPTT über die internen Schritte eines Tokens aus. Der explizite Sequenzpfad transportiert Aktivitäts- und Slow-State-Adjunkte über Tokengrenzen. |
| F05 | Der Token-Prototyp kann den kontinuierlichen Backbone auswählen und trainiert dessen gemeinsame Memory- und Bias-Parameter mit Framework-SGD. Die Parameter sind mit dem Feature `checkpoint` serialisierbar. Ein Checkpoint im Speicher erfasst Graphparameter, kontinuierliche Parameter, Token-Parameter, Optimizer und Zufallszustand an Batchgrenzen. F18 ergänzt ein versioniertes Dateiformat und einen Inferenzexport. |

Für F06 bietet [`compute::tensor::normalization`](../src/compute/tensor/normalization.rs)
RMSNorm und LayerNorm auf flachen CPU-Zeilen mit gemeinsamem affinem Skalierungsvektor und
optionalem Bias. Finite Differenzen prüfen Eingabe-, Scale- und Bias-Gradienten.
Token verwendet standardmäßig kalibrierte Zentrierung. Optional führt der
Readout RMSNorm oder LayerNorm mit festem Gain 1 vor der Sprachprojektion
aus und reicht den Framework-Gradienten an BPTT weiter. Archive mit
aktivierter Readout-Normalisierung speichern die Auswahl und Epsilon
ab Version 3. Die Versionen 1 und 2 bleiben lesbar.
Für F07 stellt [`compute::tensor::attention`](../src/compute/tensor/attention.rs)
Scaled Dot-Product Attention mit voller oder kausaler Maske und Gradienten für
Query, Key und Value bereit. Der kausale Positionsoffset ermöglicht inkrementelle
Abfragen über bereits vorliegende Keys und Values. CPU und CUDA
unterstützen außerdem einen additiven Score-Bias nach kausalem
Abstand. Der letzte Tabelleneintrag gilt auch für größere Abstände.
Die Rückwärtsrechnung summiert Gradienten je Abstandseintrag über
alle Abfragen. Finite Differenzen und ein direkter CPU-CUDA-Abgleich
prüfen die Operation.
Die Maske `SlidingCausal` unterstützt mehrere Abfragen mit
eigenem Fensteranfang und gemeinsamem Positionsoffset. Der
CUDA-Puffer für Wahrscheinlichkeiten und Score-Gradienten
benötigt je Abfrage höchstens die Fensterbreite statt der
gesamten Anzahl an Keys. Token-BPTT verwendet pro Sequenz
eine gemeinsame Attention-Aufzeichnung. Beim Suffixtraining
werden nur überwachte Query-Zeilen berechnet. Frühere Keys
und Values bleiben für diese Zeilen differenzierbar.
[`compute::tensor::positions`](../src/compute/tensor/positions.rs) liefert RoPE
mit absolutem Zeilenoffset und der inversen Rotation für Gradienten. Auswahl und
Verschaltung dieser Operationen im Sprachmodell liegen bei NERVA Token.

Für F08 kann der kontinuierliche Neuronentyp ein [Update-Gate](../src/core/gated.rs)
verwenden. Der skalare Gate-Wert hängt von der bisherigen Aktivität und vom
aggregierten Eingang ab. Er bestimmt, wie stark die neue Aktivierung den alten
Zustand ersetzt. BPTT differenziert dabei sowohl den direkten Zustandsweg als
auch den Weg durch das Gate. NERVA Token trainiert die drei Gate-Koeffizienten
und erfasst sie im Trainingscheckpoint.


N4 ergänzt die Aktivität durch einen langsamen Zustand, dessen Retention,
Eingangskopplung und Rückwirkung auf den Aktivierungskandidaten trainierbar
sind. Routing liest die sichtbare Aktivität. Für den Konvergenzabbruch zählen
Änderungen in beiden Zuständen. Die iterative Runtime ordnet beide Zustände
nach Strukturänderungen anhand der Neuronenidentität neu zu.


Für F09 kann N3 der Voraktivierung standardisierte [Rauschstichproben](../src/core/stochastic.rs)
mit trainierbarer Standardabweichung hinzufügen. Der Tape-Backward verwendet
die im Vorwärtslauf gezogene Stichprobe für die Ableitung der Standardabweichung.
Die Runtime führt dafür einen eigenen Zufallsstrom. Ein Zustandsreset lässt
diesen Strom fortlaufen. Token bewahrt seinen Stand beim Neuaufbau des Backbones
und im Trainingscheckpoint. Ohne konfiguriertes Rauschen zieht die Runtime
keine Stichproben.


Für F10 kann ein [Routing-Eingangsbudget](../src/runtime/iterative/routing.rs)
pro Neuron die stärksten positiven Amplitudengates auswählen. Bei Gleichstand
entscheidet die Synapsen-ID. Gate-Kanäle modulieren weiterhin die Einträge
außerhalb des Amplitudenbudgets. Der Rückwärtslauf hält die aufgezeichnete
Auswahl fest. Tests prüfen einen Wechsel der aktiven Pfade in einem Zyklus
mit unveränderten Neuronen- und Synapsenidentitäten. Das Budget begrenzt
die Anzahl aggregierter Beiträge. Die CPU-Referenz bewertet weiterhin die
Kandidaten des Graphen.


Für F11 kann [`GradientGrowth`](../src/training/neurogenesis.rs) pro Batch
einen Relaispfad an der Verbindung mit dem stärksten ausreichend negativen
Gewichtsgradienten vorschlagen. Der bestehende Pfad bleibt erhalten. Der
atomare Strukturplan fügt ein Neuron und zwei Synapsen bis zum konfigurierten
Neuronenlimit hinzu. NERVA Token aktiviert dies je Trainingsbatch über
`train_batch_with_growth`. AdamW übernimmt die Historie der bestehenden
Synapsen und startet die neuen Synapsen ohne Historie. Der Trainingscheckpoint
enthält den gewachsenen Graphen. Ob die Heuristik die Modellqualität
verbessert, bleibt experimentell zu prüfen.


Für F12 bewertet [`GradientPruning`](../src/training/pruning.rs) schwache
Amplitudenkanten anhand der geschätzten Verluständerung beim Entfernen
(`|Gewicht × Gradient|`). Ein Batchbudget begrenzt die Zahl der Entfernungen.
Geschützte Neuronen behalten mindestens eine Amplitudenkante je bereits
vorhandener Richtung. Durch die Entfernung isolierte, ungeschützte Neuronen
können ebenfalls entfallen. Token kann Wachstum und Pruning in einem atomaren
Plan kombinieren. Der Trainingscheckpoint bewahrt die bisher höchsten
Neuronen- und Synapsen-IDs, damit späteres Wachstum entfernte Identitäten
nicht wiederverwendet.


Für F13 kann Token einen [Phasen-Scheduler](../src/training/phases.rs)
installieren. Entwicklung erlaubt Wachstum und Pruning. Die Konsolidierung
beendet Wachstum, halbiert das Pruning-Budget mit Aufrundung und verwendet
die konfigurierte Lernratenskalierung. Fine-Tuning fixiert die Topologie und
hält die Routing-Koeffizienten fest. Das Routing wertet die aktuellen
Aktivitäten weiterhin aus. Im Inferenzmodus bleiben Gewichte und Topologie
fest.

Der Aufrufer meldet vergleichbare Qualitätsmessungen, beispielsweise den
negativen Validierungsverlust. Token liefert dazu tatsächlich angewandte
Strukturänderungen und ausgeführte Neuronen-Updates. Checkpoints enthalten
Phase, Auswertungszähler und das ausstehende Beobachtungsfenster.


Für F14 liefert `Token.Stability.Continuous` in NERVA Math Schranken für
weiche Routing-Gates, eingehende gewichtete Summen und die Zustandsübergänge
einer kontinuierlichen Zelle mit langsamem Zustand und Update-Gate.
[`continuous_bounds`](../src/runtime/iterative/stability.rs) berechnet daraus
eine hinreichende Schranke für den aktuellen Graphen. Ein Faktor unter eins
bedeutet geometrisch abnehmende Zustandsunterschiede bei identischen
externen Eingaben und identischen Rauschstichproben.

Bei hartem Schwellwert oder Routing-Budget bleibt die Tanh-Aktivität
beschränkt. Für die Sprungstellen meldet die Diagnose keinen
Kontraktionsfaktor. Die Beweise verwenden reelle Arithmetik. Die
CPU-Diagnose schätzt die Schranken numerisch für feste Parameter und
Topologie. Sie bewertet weder Rundungsfehler der Runtime noch die
Modellqualität.


Für F15 bietet NERVA Token den theoretischen Kostenrechner
`ModelSize::backbone_cost` für `M(N,L,d,K,C,V)` und
`TokenModel::backbone_cost` für den tatsächlich aufgebauten Graphen.
Beide berechnen Gewichtsspeicher sowie Kantenbesuche und Neuronen-Updates
für die konfigurierte Iterationstiefe. Kontextverarbeitung, Eingabe- und
Ausgabeschichten außerhalb des Backbones sowie Routing-Verwaltung kommen hinzu.

Der [Größenrechner in NERVA Token](https://github.com/SirGator/Nerva-Token/blob/c6ef8935487c0ab22594efa89fbc3dfd71ba2db5/src/size_cli.rs)
bestimmt vor dem Aufbau die größte passende Neuronenzahl unter zwei
Obergrenzen. Gezählt werden trainierbare Parameter und Kantenbesuche
pro Token. Die beiden Konstruktoren unterscheiden sich bei Ein- und Ausgabe.

- `size N L d K C V` berücksichtigt Embedding, Readout und die beiden
  gemeinsamen Zellparameter des zyklischen Modells. Die
  [binäre Suche](https://github.com/SirGator/NERVA_Math/blob/c1d035ac3ec0478c19d3d3ab5082bbb0d865e1cc/Token/Scaling/NeuronBudget.lean)
  nutzt die Monotonie der Schichtbreiten bei wachsendem `N`.
- `size direct N V d` reserviert zwei Portzellen pro Token und genügend
  erregende Kontakte zu den Ausgängen. Mit gemeinsamem Bias hat der
  Startgraph $Nd+2$ trainierbare Parameter. Mit individuellem Zellbias
  sind es $Nd+N+1$. Beide Varianten besuchen anfänglich $4Nd$ Kanten
  pro Token. Die optionalen Budgetwerte folgen jeweils den Größenangaben.

Beim [direkten Texttraining](https://github.com/SirGator/Nerva-Token/blob/c6ef8935487c0ab22594efa89fbc3dfd71ba2db5/examples/train_neural.rs)
verwendet `plan` die tatsächliche Vokabulargröße nach dem BPE-Training.
Mit `--budget` berechnet der Trainer vor jeder möglichen Relaisgeburt den
Aufwand für zwei neue Synapsen und gegebenenfalls einen Zellbias.
Die [Lean-Sätze](https://github.com/SirGator/NERVA_Math/blob/c1d035ac3ec0478c19d3d3ab5082bbb0d865e1cc/Token/Scaling/DirectBudget.lean)
beschreiben Mindestgröße und Budgeterhalt unter diesen Strukturregeln.
Die Grenzen gelten für den jeweiligen Graphen. Optimiererspeicher,
Aktivierungen und die Rückwärtsrechnung sind separat zu messen.

Die [Vokabulargrenze](https://github.com/SirGator/NERVA_Math/blob/1931891da05c7359888c7bfd9d2846625581e929/Token/Scaling/VocabularyBudget.lean)
gibt an, wie viele Tokenpaare im Startgraphen Platz haben. Die Option
[`--fit-merges`](https://github.com/SirGator/Nerva-Token/blob/c6697cb679f1ed87dd04c0ed5771c4cd8badac1f/examples/train_neural.rs)
begrenzt die BPE-Schritte und erhält das Grundalphabet. Im
[Vergleich mit beiden Budgetgrenzen](https://github.com/SirGator/Nerva-Token/blob/c6697cb679f1ed87dd04c0ed5771c4cd8badac1f/docs/benchmarks/direct-budget.md)
löst der Graph mit individuellem Zellbias über fünf Starts 307 von
320 Verbpaaren, der größere Graph mit gemeinsamem Bias kein Paar.
Bei englischer Prosa bleibt der Vergleich nach den vorab festgelegten
Kriterien offen.

`calibrate_continuous_backbone` leitet die Eingabeskala aus der gewünschten
externen Maximalamplitude ab. Die Methode skaliert die Gewichte anhand der
analytischen Gain-Schranke und misst die Readout-Skala auf Kalibrierungstokens.
Die Schranke wird mit den tatsächlich gespeicherten Gewichten erneut geprüft.
Die Kalibrierung gilt für den erzeugten Graphen und seine Parameter.
`TokenModel::from_size` baut eine kontinuierliche Referenzvariante direkt
aus den sechs Variablen. Sie verteilt die Neuronen auf die gewünschten
Schichten und konstruiert genau `d` ausgehende Kanten pro Neuron. Das
Kontext-API wertet die letzten `C` Tokens aus einem zurückgesetzten Zustand
aus. Initialisierung und Kalibrierung folgen festen Referenzregeln.
Ein empirisches Skalierungsgesetz für Modellqualität bleibt offen.


Für F16 nutzt die iterative Runtime den gemeinsamen Compute-Backend-Pfad auch
für kontinuierliche Zellen. CUDA berechnet Aktivierung, Gate und langsamen
Zustand zeilenparallel und liefert die Übergangsdaten für den CPU-Backward.
Der CUDA-Tensorpfad für biologische Neuronen verwendet den vorhandenen
analytischen Backend-Kernel. In NERVA Token aktiviert das Cargo-Feature
`cuda` die Methode `use_cuda`. Der ausgewählte Backend bleibt über
Trainingsbatches und Checkpoint-Wiederherstellung hinweg aktiv.

Affine RMSNorm und LayerNorm stehen über `CudaCompute::normalize` und
`normalize_backward` auf der GPU zur Verfügung. Tests vergleichen Ausgabe
sowie Gradienten für Eingabe, Skalierung und Bias mit der CPU-Referenz.
Volle und kausale Attention sind über `CudaCompute::attention` verfügbar.
Der Rückwärtslauf verwendet die auf dem Gerät gehaltenen Projektionen und
Softmax-Gewichte. Ein Hardwaretest vergleicht Ausgabe und Q/K/V-Gradienten
mit der CPU-Referenz. Die aktuelle CUDA-Referenz speichert eine dichte
Wahrscheinlichkeitsmatrix und ist für die Funktionsprüfung ausgelegt.
Routing, Aggregation und Zell-Backpropagation laufen auf dem Host. Die getesteten CUDA-Zellübergänge übertragen ihre
Daten pro Aufruf.

[`CudaLinear`](../src/compute/cuda/linear.rs) stellt dichte Projektionen und
Gradienten für Eingaben und Gewichte über cuBLAS bereit. Die SwiGLU-Referenz
im Token-Trainer nutzt diesen Pfad für ihre dichten Schichten. Auf der RTX
3060 liefen 32 Modellupdates bei 5 Mio. Parametern 9,14-mal und bei 20 Mio.
Parametern 9,30-mal schneller als auf der CPU. Die Messung umfasst die
Updates einschließlich Transfers und Optimierer. Bei 20 Mio. Parametern
unterschieden sich die Validierungsverluste um 0,000005 Nats pro Token.
Die Medium- und Large-Paare laufen mit den per Validierung gewählten
Spitzenlernraten 0,0012 beziehungsweise 0,0006. Bei Small erzielte die
SwiGLU-Referenz nach 4.096 Updates für die Seeds 17 und 37 auf beiden
Testabschnitten den niedrigeren Verlust. Jedes Endarchiv wurde auf
denselben 77.364 separaten Zielübergängen geprüft.
[Versuchsprotokoll](https://github.com/SirGator/Nerva-Token/blob/815f907/docs/benchmarks/scale-training.md#small-vergleich-mit-der-swiglu-referenz)


Beim segmentweisen NERVA-Training verwendet der Ausgabekopf jetzt
auch die geräteresidente CUDA-Projektion aus dem gepackten Training.
Sie summiert die Kopfgradienten in Tokenreihenfolge und liefert beim
Replay die Eingabegradienten. In gepaarten Trainingsmessungen halbierte
sich die Updatezeit für Medium und sank bei Large von 18,774 auf
8,639 Sekunden. Die Modell- und Trainingsarchive der Messpaare waren
bytegleich. Beim fortgesetzten 100-Mio.-Checkpoint sank die Updatezeit
von 99,367 auf 40,379 Sekunden. Beide NERVA-Archive und das Referenzarchiv
waren bytegleich. Die Validierungsauswahl für den größeren
100-Mio.-Vergleich läuft. [Messprotokoll](https://github.com/SirGator/Nerva-Token/blob/ab3016c/docs/benchmarks/scale-training.md#cuda-ausgabekopf-beim-100-mio-checkpoint)

Der gemeinsame BPTT-Kernel nutzt die Soft- und Sparse-Routing-Ableitung
auf Graphen mit mehreren Kanten je Neuron wieder. Die Ableitung wird
pro Quellaktivität berechnet und Gate-Kanäle werden über den bestehenden
Index verarbeitet. In vier gepaarten CUDA-Segmentupdates blieben
Verluste, Modellarchive und Trainingsarchive identisch. Die mediane
Updatezeit sank bei 5 Mio. Parametern von 2,537 auf 2,025 Sekunden
und bei 20 Mio. von 8,967 auf 6,704 Sekunden. In einer separaten
Large-Messung beanspruchte der rekurrente Backward noch 2,576 von
6,847 Sekunden.

Für F17 führt [`for_each_ordered`](../src/compute/parallel.rs) unabhängige
Batch-Elemente in begrenzten Gruppen parallel aus. NERVA Token teilt die
Embedding- und Head-Parameter zwischen den Workern. Jede Sequenz hat
ihren eigenen neuronalen Zustand. Pro Batch werden Gradienten in
Eingabereihenfolge reduziert, danach folgt ein gemeinsames Update
einschließlich der konfigurierten Strukturänderungen.

Der explizite Parallelpfad vergibt reproduzierbare Zufallsströme in
Sequenzreihenfolge. Die Worker-Anzahl verändert diese Zuteilung nicht.
Mit CUDA laufen die lokalen Zellübergänge auf dem ausgewählten Gerät.
Die Host-Worker teilen den CUDA-Stream. Für die Inferenz bündelt `run_inference_batch` die aktiven Zeilen mehrerer
Sequenzen pro internem Schritt in einem Backend-Aufruf. Token verwendet den
Pfad über `evaluate_batch_packed` auch bei unterschiedlich langen Sequenzen.
Die Zustände und Halteentscheidungen bleiben unabhängig. `run_recorded_batch`
zeichnet zusätzlich die für BPTT benötigten Übergänge je Sequenz auf.
Bei aktiviertem CUDA bündelt `train_batch_parallel` die kontinuierlichen
Vorwärtsschritte in Gruppen bis zur gewählten Worker-Zahl. Der CPU-Backward
nutzt die getrennten Tapes und reduziert Gradienten in Eingabereihenfolge.


Für F18 speichert NERVA Token mit dem Feature `checkpoint` versionierte
Trainingsarchive und getrennte Inferenzexporte. Beide Formate enthalten
die gewachsene Topologie, die kalibrierten Skalen und das geordnete
Vokabular. Trainingsarchive enthalten zusätzlich die AdamW-Zustände,
den Phasenstand und das ausstehende Beobachtungsfenster.
Wiederherstellung beginnt an einer Sequenzgrenze. Die Geräteauswahl
wird beim Laden lokal getroffen.


Für F19 führt die Runtime Inferenz ohne das Protokoll der Zwischenschritte
aus. Die finale Aktivität und die Halteentscheidung folgen derselben
Schrittlogik wie im Trainingspfad. NERVA Token kann Embedding und Readout
als [INT8-Zeilen mit individuellen Skalen](../src/compute/tensor/quantization.rs)
speichern und exportieren. Die Projektion liest die komprimierten Gewichte
direkt. Zustände, Synapsengewichte und Readout-Bias bleiben in FP32.


Für F20 vergleicht `Nerva_Tokens/examples/compare.rs` den kontinuierlichen
zyklischen Backbone mit einem nahezu parametergleichen kausalen Transformer.
Die drei Seeds und zwei Trainingsbudgets sowie der feste Testsplit sind in
`Nerva_Tokens/docs/benchmarks/architecture-copy.md` dokumentiert. Auf dieser
Aufgabe erzielt der Transformer den niedrigeren Testverlust und den
höheren Durchsatz. Ein Skalierungsvorteil des NERVA-Backbones ist damit
weiterhin eine offene Forschungsfrage.

Der Dokumentationspilot in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`
ergänzt einen zusammenhängenden Testabschnitt mit 752 Zeichenprognosen,
drei Parameterbudgets und zwei Update-Zahlen. Er berichtet Qualität und
CPU-Zeit getrennt. Die gemessenen Unterschiede hängen von Aufgabe und
Trainingsbudget ab.

Der Modus `prose-hybrid` vergleicht auf demselben Dokumentationssplit
reines Sequenz-BPTT mit zwei lokalen Oja-Lernraten. Je Größe und Seed
beginnen die Varianten aus demselben Checkpoint. Messwerte und
Wiederholungsbefehl stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Der Modus `prose-depth` variiert die feste Iterationstiefe aus jeweils
demselben Checkpoint. Auf dem Dokumentationssplit erreichte ein Graph
mit 1.088 Parametern und zwei internen Schritten bei gleichem theoretischen
Kantenbudget einen niedrigeren mittleren Testverlust als ein Graph mit
2.120 Parametern und einem Schritt. Das Ergebnis gilt für den gemessenen
Textsplit und das getestete Trainingsbudget. Versuchsaufbau und Rohdaten
liegen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md` und der
zugehörigen CSV-Datei.

NERVA Token nutzt die vorhandene Runtime-Haltesteuerung auch für eine
variable Iterationstiefe des kontinuierlichen Backbones. Konvergenz
und Neuronen-Update-Budget können jeden Tokenlauf nach einer Mindestzahl
von Schritten vorzeitig beenden. BPTT arbeitet mit den ausgeführten
Übergängen. Die Halteentscheidung selbst ist diskret. Adaptive Archive
speichern die Regel ab Version 2. Archive mit fester Schrittzahl
verwenden weiter Version 1.

Der Benchmark `prose-halting` misst den Einfluss adaptiver Konvergenz
auf Verlust und Durchsatz. Mit Toleranz 0,1 sank die mittlere Tiefe von
vier auf rund drei Schritte. Die beiden größeren Modelle erzielten
dabei auf dem Dokumentationssplit einen ähnlichen Testverlust wie mit
vier festen Schritten. Der kleinste Graph schnitt in diesem Versuch
mit zwei festen Schritten am besten ab. Rohdaten und Versuchsaufbau
stehen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Für N4 kann `continuous_weighted_bounds` Aktivität und langsamen Zustand
in unterschiedlichen Einheiten vergleichen. Der Abstand ist das Maximum
aus Aktivitätsdifferenz und langsamer Zustandsdifferenz geteilt durch
eine positive Skala. Auf einem getesteten zyklischen Graphen bescheinigt
die gewichtete Schranke eine Kontraktion, während die Schranke mit
Einheitsskala dafür zu groß ausfällt. Die Eingangs- und Zustandsradien
behalten ihre ursprünglichen Einheiten. Die Diagnose ist unabhängig
von der im Token-Benchmark verwendeten Halteschwelle.
Der Lean-Satz `continuous_pair_weighted_step_bound` formalisiert die
Skalierung für den kontinuierlichen Zweizustandsübergang ohne Update-Gate.

Die gewichtete Norm kann auch die Kalibrierung steuern. Das Framework
bestimmt per Bisektion einen gemeinsamen Multiplikator für die
Synapsen. Token prüft die Schranke nach dem Runden der Gewichte erneut.
Der bestehende Kalibrierungsaufruf verwendet die Einheitsskala.
Für einen getesteten N4-Backbone ermöglicht die Skala 0,25 ein
Kontraktionsziel von 0,9, das mit der Einheitsskala bereits für die
isolierte Zellendynamik außerhalb der Schranke liegt. Das Zertifikat
bezieht sich auf den kalibrierten Zustand des Graphen.

Die automatische Kalibrierung leitet die Skala des langsamen Zustands
aus dem Ziel und der Rekurrenz ab. Für einen festen Synapsenmaßstab
liefert die langsame Zustandszeile eine Untergrenze für diese Skala.
Die Aktivitätsschranke wächst mit der Skala. Die Bisektion prüft daher
je Synapsenmaßstab eine aufgerundete Skala an dieser Untergrenze und prüft das
Zertifikat nach der Rundung erneut. Beim getesteten N4-Modell lässt
das Verfahren für dasselbe Ziel von 0,9 höhere eingehende Gewichte
zu als die manuell gewählte Skala 0,25.

Der optionale Token-Trainingsaufruf
`train_batch_with_contraction_bound` prüft die gewichtete Schranke nach
dem Batch. Er berücksichtigt die neuen Embeddings, Zellparameter,
Routing-Gewichte und die optionale Strukturänderung. Dafür trainiert
er auf einer Kopie des Batch-Checkpoints und übernimmt das Ergebnis
erst nach erfolgreicher Prüfung. Bei Ablehnung bleiben Modellzustand
und Optimizer erhalten. Die Schranke vergleicht Übergänge bei
identischen Eingaben und identischer Rauschrealisierung.

Deterministische Tanh-Backbones mit konstanter Eingabe können über
`run_to_fixed_point` bis zu einer gewichteten Zustandstoleranz laufen.
Bei einer Kontraktionsschranke q unter eins ist der Fehler nach dem
letzten Übergang höchstens q/(1−q) mal dessen Zustandsänderung.
Lean prüft diese Abschätzung für eine Kontraktion mit Fixpunkt.
Die Runtime meldet getrennt, ob die Toleranz erreicht oder das
Schrittlimit ausgeschöpft wurde. Die Abschätzung bezieht sich auf
reelle Arithmetik. NERVA Token stellt den Aufruf für einzelne Tokens
über `forward_to_fixed_point` bereit.

F07 ist auch im Token-Inferenzpfad nutzbar. Eine Attention-Sitzung hält
die letzten Readout-Zeilen und berechnet die gewichtete Summe für den
jeweils aktuellen Token mit dem Framework-Kernel. Optional dreht RoPE
Queries und Keys anhand ihrer absoluten Position in der Sitzung. Die
Werte bleiben ungedreht. Die Sprachprojektion erhält eine Mischung aus
aktuellem Readout und Attention-Ergebnis. Der optionale Pfad ist in
Kontextvorhersage und Greedy-Generierung verfügbar. Die Projektionen
dieser Variante sind parameterfrei. `train_batch_with_attention`
verwendet dasselbe Fenster im Sequenztraining. Die Gradienten aus Query,
Key und Value fließen einschließlich inverser RoPE-Transformation
durch Readout und BPTT in den gemeinsamen Graphen und die Embeddings.

Der F20-Modus `prose-attention` vergleicht den Standard-Readout mit
drei kausalen Attention-Varianten bei identischer Parameterzahl.
Auf dem Dokumentationssplit profitiert das kleinste Modell im
Seed-Mittel. Bei den beiden größeren Modellen steigt der mittlere
Testverlust. Die Rohdaten und der Reproduktionsbefehl liegen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Mit ausgewähltem CUDA-Backend verwendet Token die Framework-Kernels
für RMSNorm, LayerNorm und Attention im Vorwärtslauf und in der
Rückwärtsrechnung. RoPE und die übrige Sequenz-Rückwärtsrechnung
laufen auf der CPU. Die RTX-3060-Tests prüfen die Verluste,
Graph-Updates und Logits gegen die CPU-Referenz.

Der F20-Modus `prose-device` misst den vollständigen CPU- und
CUDA-Token-Pfad auf derselben Teilmenge des Dokumentationssplits.
Für die beiden kleinen Modelle war die CPU mit Standard-Readout
sowie mit LayerNorm und Attention schneller. Die Testverluste
stimmten pro Paar auf sechs Dezimalstellen überein. Details und
Rohdaten stehen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Gepacktes Token-Training und gepackte Inferenz sammeln die Readout-Zeilen
aller aktiven Sequenzen pro Tokenposition. RMSNorm oder LayerNorm
verarbeitet die Matrix in einem Aufruf. Im CUDA-Training erhält auch
der Rückwärtskernel alle Readout-Seeds dieser Position zusammen.
Die Reduktion der Sequenzgradienten und die Zuordnung der Ergebnisse
bleiben geordnet. Die Änderung betrifft die Normalisierung
des Readouts.

Mit `prose-packed` wurde die gepackte CUDA-Verarbeitung mit LayerNorm
bei gleicher Batchgröße vermessen. Acht gleichzeitig ausgeführte
Sequenzen erhöhten den Testdurchsatz auf der RTX 3060 gegenüber
serieller CUDA-Ausführung um den Faktor 3,05 bis 5,16. Bei den zwei
untersuchten Modellgrößen hatte die serielle CPU weiterhin den höheren
Durchsatz. Rohdaten und Reproduktion stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Das kontinuierliche CUDA-Backend verwendet Staging-Puffer für Eingaben,
Parameter und Ausgaben über mehrere Schritte hinweg. Backend-Klone
teilen die Puffer und serialisieren ihre Benutzung. Ein Hardwaretest
prüft gleichzeitig arbeitende Klone mit wechselnden Batchgrößen gegen
die CPU-Referenz. Der gepaarte `prose-packed`-Vergleich findet bei
identischem Testverlust einen höheren CUDA-Testdurchsatz auf der RTX 3060.

`TokenModel::from_network` übernimmt einen bestehenden Framework-Graphen
als kontinuierlichen Backbone. Der Aufrufer ordnet vorhandene Neuronen-IDs
den Ein- und Ausgaberollen zu. Der Konstruktor behält Topologie,
Synapsengewichte und individuelle biologische Zellparameter bei und
initialisiert die sprachspezifischen Parameter. Die kontinuierliche
Runtime beginnt mit eigener zurückgesetzter Aktivität. Ein Integrationstest
führt zuerst Sensory-Ereignisse aus, übernimmt den Graphen in Token
und vergleicht Vorhersage und Sequenztraining nach Checkpoint-Restore.

Das Token-Training übernimmt die Plastizitätskennzeichnung des
gemeinsamen Graphen. Nichtplastische Kanten behalten ihr Gewicht
und ihren AdamW-Zustand. Ihre Gewichte zählen beim Eingangsbudget
mit, während bei Überschreitung nur plastische Gewichte skaliert
werden. Gradientenbasiertes Pruning erhält nichtplastische Kanten.
Sie leiten weiterhin Signale und Zustandsgradienten weiter.

Die kontinuierliche Token-Kalibrierung erhält ebenfalls die Gewichte
nichtplastischer Kanten. Für jede Zielzeile fließt deren Betrag fest
in die Schranke ein. Die Bisektion skaliert nur den plastischen Anteil.
Das gilt für manuelle und automatisch abgeleitete Skalen des langsamen
Zustands. Falls selbst bei null plastischem Gewicht keine ausreichende
Schranke vorliegt, bleibt das Modell beim Kalibrierungsversuch unverändert.

Iterative Runtime und Token berücksichtigen nun auch deaktivierte
Synapsen des gemeinsamen Graphen. Ihre Identitäten und Gewichte
bleiben verfügbar. Deaktivierte Amplitudenkanten übertragen kein
Signal, und deaktivierte Gate-Kanten verändern die Ziel-Gates
nicht. Sie gehen weder in die Stabilitätsschranke noch in das
Eingangsbudget ein. Token erhält ihre Gewichte bei Training und
Kalibrierung. Nach einer expliziten Reaktivierung liest
`refresh_edges` den neuen Zustand ein.

`TokenModel::use_gate_channels` weist bestehenden Synapsen die
Framework-Rolle `SignalChannel::Gate` zu. Diese Kanten modulieren die
eingehenden Gates ihres Ziels und tragen keine Amplitude bei. Der
Token-Pfad erhält die Rollen bei Kalibrierung, Batch-Verarbeitung
und Wiederherstellung. Version 4 der Token-Archive speichert die
Gate-IDs. Archive ohne Gate-Kanäle verwenden weiterhin die bisherigen
Versionen.

Der F20-Modus `prose-dynamics` vergleicht N0 bis N4 auf derselben
kontinuierlichen Topologie. Beim kleinsten Modell erzielt die getestete
Gate-Dynamik N2 den niedrigsten mittleren Testverlust. Bei den beiden
größeren Modellen erzielt die getestete Zweizustandsdynamik N4 den
niedrigsten Mittelwert. Das Ergebnis gilt für die getesteten
Initialisierungen und den Dokumentationssplit. Der biologische
Spiking-Pfad N5 wird separat in `prose-spikes` untersucht. Bei gleichem
biologischem Graphen vergleicht der Versuch drei Eingangspegel. Höherer
Drive erzeugt Spikes und verbessert in diesem Pilot den mittleren
Testverlust der kleineren Größe, während er ihn bei der größeren
verschlechtert. Rohdaten und Reproduktion stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Der F20-Modus `prose-structure` misst F11 und F12 gemeinsam und einzeln
auf identischen Startgraphen. Pruning entfernte 32 Kanten je Lauf,
Neurogenese ergänzte 16 bis 22. Die mittleren Testverluste blieben
auf dem Dokumentationssplit nahe an der festen Referenz. Versuchsaufbau,
Grenzwerte und Rohdaten stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

F05 unterstützt im Framework zusätzliche kontinuierliche Bias-Werte
pro Neuronen-ID. Sie verändern die Voraktivierung bei unverändertem
Gate-Eingang und unveränderter langsamer Zustandsdynamik. BPTT liefert
den Bias-Gradienten je Neuronenzeile sowie weiterhin seine Summe für
den gemeinsamen Bias. Die voreingestellte Ausführung nutzt keine
individuellen Offsets. CPU und CUDA unterstützen die Offsets auch in
gepackten Schritten. Token trainiert ausgewählte Offsets mit derselben phasenabhängigen
Lernrate wie die übrigen Zellparameter. Solange mindestens ein Offset
aktiviert ist, bleibt der gemeinsame Bias fixiert. Der Checkpoint
speichert die Auswahl und Werte nach Identität. Neu geborene Neuronen
starten ohne individuellen Offset. Archivversion 5 speichert die
Offsets auch in Trainingsdateien und Inferenzexporten.

Der F20-Modus `prose-bias` vergleicht den gemeinsamen Bias mit
Readout-Offsets und Offsets für alle Neuronen. Auf diesem kurzen
Dokumentationspilot verbesserten die Readout-Offsets den Testverlust
in allen gepaarten Läufen. Das Training zusätzlicher Offsets im
restlichen Graphen brachte einen geringen weiteren Gewinn.
Versuchsaufbau und Rohdaten stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Kontinuierliche Neuronen unterstützen zusätzlich individuelle
Offsets auf den gemeinsamen Zustandsfaktor. Die Runtime speichert
sie nach Neuronen-ID und zeichnet pro Übergang den effektiven
Faktor auf. BPTT liefert sowohl den individuellen Gradienten als
auch die Summe für den gemeinsamen Faktor. Die Stabilitätsdiagnose verbindet den effektiven Faktor jeder
Zeile mit deren eigener Eingangs- und Routing-Schranke.
CPU und CUDA führen unterschiedliche Faktoren in gepackten
Schritten aus. Token trainiert ausgewählte Zustandsfaktor-Offsets über BPTT. Wie
beim Bias bleibt der gemeinsame Wert fixiert, wenn individuelle
Offsets aktiv sind. Archivversion 6 speichert beide Offset-Arten
nach Neuronen-ID und lädt frühere Archivversionen weiterhin.

Bei individuellen Zustandsfaktoren nutzt die Stabilitätsdiagnose
den größten vollständigen Zeilenbeitrag. Sie addiert die jeweils
zusammengehörigen Größen für Gedächtnis, Routing und langsamen
Zustand. In einem asymmetrischen Zweierzyklus sinkt die analytische
Schranke damit von 1,35 auf 0,8. Das Ziel 0,85 ist möglich, ohne
die Synapsengewichte zu skalieren. Der Test vergleicht außerdem
zwei Trajektorien mit identischem Eingang nach der Initialisierung.

`prose-memory` misst den Effekt trainierbarer Zustandsfaktor-Offsets
mit denselben Neuronenrollen wie `prose-bias`. Bei beiden Größen
blieben die mittleren Testverluste nahe an der gemeinsamen
Referenz. Die gelernten Zustandsfaktor-Offsets waren klein, und alle
resultierenden Kontraktionsschranken lagen unter eins. Die Messdaten
stehen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

`train_batch_through_sequence_parallel` verbindet Sequenz-BPTT mit
dem parallelen Token-Trainingspfad. Unter CUDA werden aktive
Vorwärtsschritte mehrerer Sequenzen gebündelt. Die Rückwärtsrechnung
auf der CPU trägt Aktivitäts- und Slow-State-Gradienten nur innerhalb
derselben Sequenz weiter. Sobald eine Sequenz endet, wird ihr Tape
rückwärts verarbeitet und freigegeben. Die Batch-Reduktion erfolgt
weiterhin in Eingabereihenfolge.

`prose-packed-bptt` misst F17 mit Gradienten über Tokengrenzen
auf Graphen bis 1.536 Neuronen und 33.080 trainierbaren Parametern.
Die CUDA-Bündelung verkürzte die Trainingszeit gegenüber serieller
CUDA-Ausführung. Bei den gemessenen Größen und acht Sequenzen
pro Batch blieb die serielle CPU schneller. Versuchsaufbau und
Rohdaten stehen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Gepackte und parallele kontinuierliche Sequenzen verwenden
`ContinuousExecutionTemplate`. Die Lanes teilen den Graphen und
seine Kantentabelle per Referenzzählung. Aktivität, Zeit, Slow-State
und Zufallsstrom gehören jeder Lane separat. Bei einer Graphmutation
erhält die betroffene Lane eine eigene Kopie. Ein Regressionstest
prüft die gemeinsame Speicheridentität und die Isolation nach
einer Gewichtsänderung.

Der Token-Trainingspfad übergibt aufgezeichnete Läufe an
`Tape::from_run`. Das Tape übernimmt Ausgaben, Gates,
Kantenbeiträge und Zellübergänge aus dem Bericht. Der
Rückwärtskernel teilt die unveränderliche Kantentabelle mit der
Ausführung. Ein Regressionstest prüft identische Tape-Inhalte,
wiederverwendete Puffer und eine stabile Kantentabelle nach
späteren Graphänderungen.

`train_batch_truncated` begrenzt das BPTT-Tape pro aktiver Sequenz
auf ein konfigurierbares Fenster von Tokenvorhersagen. Die
Vorwärtsaktivität und der langsame Zustand laufen über Fenstergrenzen
weiter. Der Rückwärtslauf beginnt an jeder Grenze mit neuen
Adjunkten. Ein Fenster von eins entspricht BPTT innerhalb eines
Tokens. Deckt ein Fenster die ganze Sequenz ab, entspricht das Update
dem vollständigen Sequenz-BPTT. Der Pfad ist seriell, parallel
auf der CPU und mit gepackten CUDA-Vorwärtsschritten verfügbar.

`prose-truncated` misst den Speicherbedarf von F17 bei Sequenzen
bis 512 Zeichen. Bei 384 Neuronen sank die Prozessspitze mit einem
BPTT-Fenster von 16 von 92,63 auf 9,66 MiB. Bei diesem Trainingsbudget
blieb der Testverlust nahe an der Referenz mit vollständigem BPTT.
Versuchsaufbau und Rohdaten stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

`train_batch_checkpointed` erhält die vollständige BPTT über
Tokengrenzen. Der erste Vorwärtslauf speichert an Segmentgrenzen
nur Aktivität, langsamen Zustand, Zeit und Zufallsstrom. Im
Rückwärtslauf wird je Segment ein Tape neu berechnet. Die
Adjunkte werden über Segmentgrenzen weitergereicht. Die
Rekonstruktion setzt denselben numerischen Backend-Pfad und
dieselbe statische Konfiguration voraus. Der Token-Aufruf
verarbeitet die Sequenzen seriell. Ein stochastischer Test
prüft die Übereinstimmung mit vollständigem BPTT über mehrere
Batches.

Der F20-Modus `prose-replay` misst die segmentweise Neuberechnung
bei vollständigem BPTT. Bei 384 Neuronen und Segmentgröße 16 sank
die Prozessspitze im CPU-Pilot von 92,60 auf 9,68 MiB, während die
mittlere Trainingszeit um rund 37 Prozent stieg. Die gepaarten
Testverluste stimmen auf sechs Dezimalstellen überein.
Versuchsaufbau und Rohdaten stehen in
`Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Die segmentweise Neuberechnung ist im gepaarten Texttrainer über
`--replay-segment` verfügbar. Der 100-Mio.-Funktionstest führte mit
Segmentlänge zwölf und Kontext 256 je 512 Trainingsziele aus. Der
NERVA-Export wurde erneut geladen und auf unveränderten Verlust
geprüft. Der gesamte Trainer erreichte 7,56 GiB residenten Speicher.
Eine vollständige Skalierungsreihe zur Sprachqualität steht aus.
[Messprotokoll](https://github.com/SirGator/Nerva-Token/blob/e2dd1b6/docs/benchmarks/scale-training.md#segmentweise-neuberechnung-für-große-vergleichsläufe)

`prose-int8` quantifiziert F19 an drei Modellgrößen bis 1.536 Neuronen.
INT8 spart 71 bis 75 Prozent der Bytes im Embedding und linearen
Readout. Auf dem Dokumentationssplit blieben je Größe 98,94 bis
99,91 Prozent der Top-1-Vorhersagen gleich. Versuchsaufbau und
Rohdaten stehen in `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

`prose-context` ergänzt den F20-Vergleich mit dem kausalen
Transformer um Kontextlängen von 48 und 512 Zeichen. Die
Trainingszeit von NERVA stieg auf dem getesteten Split weniger
stark. Der Transformer hatte bei beiden Längen die kürzere
absolute Trainingszeit. Die Daten gelten für zwei nahezu
parametergleiche Modellpaare und acht Updates.

Der F20-Modus `delayed-copy` prüft den Abruf von vier Nutzzeichen
nach variabler Verzögerung. Auf dem festen Kopiersplit stieg der
Kopierverlust beider Architekturen bei längeren Verzögerungen.
Bei 64 zusätzlichen Schritten lag er für beide über einer
Gleichverteilung auf den Nutzzeichen. Versuchsaufbau und Rohdaten
liegen in `Nerva_Tokens/docs/benchmarks/architecture-copy.md`.

`train_batch_supervised_suffix` führt vollständiges Sequenz-BPTT
mit Verlust ab einer angegebenen Vorhersageposition aus. Frühere
Übergänge behalten ihren Einfluss auf spätere Ziele und erhalten
deren rückwärts transportierte Gradienten. Im
`delayed-copy-suffix`-Versuch senkte diese Gewichtung den
Kopierverlust beider Architekturen gegenüber Training auf allen
Zeichen. Versuchsaufbau und Rohdaten stehen in
`Nerva_Tokens/docs/benchmarks/architecture-copy.md`.

`train_batch_with_attention_on_suffix` kombiniert das Training auf
einer Ziel-Fortsetzung mit kausaler Readout-Attention. Unbeaufsichtigte
Präfixpositionen bleiben als Keys und Values differenzierbar.
Ein Finite-Differenzen-Test prüft den Gradienten eines
Präfix-Embeddings. Auf dem Kopiersplit mit Verzögerung 64 verbesserte
die parameterfreie Attention den mittleren Kopierverlust nach
24 Updates nicht. Die Ergebnisse stehen in
`Nerva_Tokens/docs/benchmarks/architecture-copy.md`.

Der Token-Readout unterstützt außerdem optionale diagonale Query-,
Key- und Value-Projektionen. Sie benötigen zusammen drei Parameter
pro Readout-Dimension. Sie starten als Identität und werden per SGD
mit der Readout-Lernrate optimiert. RoPE und die Projektionen gehen
in die exakte Rückwärtsrechnung ein. Trainingsarchive und
Inferenzexporte sichern die Projektionsparameter.
Im Kopierversuch mit Verzögerung 64 blieb der mittlere Kopierverlust
mit den 72 zusätzlichen Parametern nach 24 Updates praktisch gleich
(1,120020 gegenüber 1,120016 Nats pro Zeichen).

Nach 96 Updates im selben Kopierversuch erreichten die beiden
NERVA-Attention-Varianten rund 1,1291 Nats pro Zeichen und der
Readout ohne Attention 1,1314. Die ähnlich großen Transformer
erreichten je nach Parameterbudget 0,5937 beziehungsweise 0,5554.
Damit sind längeres Training und lernbare diagonale Projektionen
für diese Konfiguration experimentell geprüft.

NERVA Token nutzt den kausalen Abstandsbias optional in
Streaming-Inferenz und Sequenz-BPTT auf CPU und CUDA. Die
Trainingsphase steuert seine Updates über die Readout-Lernrate.
Trainings- und Inferenzarchive ab Version 8 speichern die
Bias-Tabelle. Frühere Archivversionen bleiben lesbar.
Mit 72 trainierbaren Abstandseinträgen blieb der Kopierverlust nach
96 Updates praktisch gleich (1,129114 gegenüber 1,129115 Nats pro
Zeichen bei parameterfreier Attention).

Die Diagnose mit vorgegebenem Abrufabstand senkte den Kopierverlust
auf 0,367064 Nats pro Zeichen. Damit ist das Kopiersignal in den
frühen Readouts für diese Aufgabe nachgewiesen. Das Erlernen des
Abrufabstands bleibt ein eigenes experimentelles Ziel.

Ausgehend von einer Nulltabelle erreichte die separate Bias-Lernrate
100 nach 96 Updates bei zwei von drei Seeds einen Kopierverlust
unter dem Gleichverteilungswert. Bei Rate 1.000 gelang das bei einem
Seed. Der Versuch zeigt, dass das Modell bei dieser Aufgabe aus den
Kopierzielen lernen kann. Verlässlichkeit über Seeds und Aufgaben
bleibt offen.

Die Analyse der trainierten Bias-Tabellen bestätigte den korrekten
Abrufabstand bei drei von drei Seeds mit Verzögerung 16 und zwei
von drei Seeds mit Verzögerung 64. Nullsetzen ausschließlich der
Bias-Tabelle hob den Gewinn bei allen fünf erfolgreichen Seeds auf.
Die beiden Verzögerungen wurden in getrennten Modellen trainiert.

Beim gemeinsamen Training auf Verzögerungen 16 und 64 lernte
ein Seed beide Abrufabstände. Die anderen zwei Seeds blieben
jeweils bei einer der beiden Verzögerungen oberhalb von
`ln(3)`. Die trainierte Tabelle reduzierte den mittleren
Kopierverlust gegenüber einem eingefrorenen Nullbias von 1,1281
auf 0,8407 Nats pro Zeichen. Zuverlässiger Abruf über mehrere
Abstände bleibt ein experimentelles Ziel.

Für F17 kann Token auch Attention-BPTT auf unabhängige
Sequenz-Worker verteilen. Query-, Key-, Value- und
Abstandsbias-Gradienten werden in Eingabereihenfolge reduziert.
Die CPU-Tests prüfen bitgleiche Ergebnisse zwischen Workerzahlen
im selben Ausführungspfad. Der CUDA-Test prüft numerische
Übereinstimmung mit der CPU-Referenz einschließlich längerer
Sequenzen im Batch. Auf CUDA bündelt der Worker-Pfad die
Backbone-Übergänge der aktiven Sequenzen. Attention, Suffixmaske
und BPTT bleiben je Sequenz eigenständig.

Das Profil der gemeinsamen Sliding-Causal-Attention misst bei
128 bis 2.048 Sequenzpositionen eine Beschleunigung von 1,72× bis
2,06× auf CPU und 28,95× bis 45,63× auf CUDA gegenüber einzelnen
Fensteraufrufen auf demselben Backend. Auf den gemessenen Formen
ist die gemeinsame CPU-Ausführung schneller als die CUDA-Ausführung
mit Host-Transfers. Der [Mikrobenchmark](benchmarks/sliding-attention.md)
umfasst Vorwärts- und Rückwärtsrechnung der Attention.

Ein Warp pro Zeile beschleunigt die gemeinsame CUDA-Attention
in einer Wiederholungsmessung um 6,56× bis 15,86× gegenüber dem
früheren CUDA-Kernel. Bei 2.048 Positionen und Breite 96 lagen
die Mediane bei 3,02 ms auf CUDA und 12,52 ms auf CPU. Diese
Werte betreffen die Attention-Operation inklusive ihrer
Host-Transfers. Das gesamte Token-Training bleibt separat zu messen.

Der vollständige Token-Pfad wurde mit LayerNorm und Attention
auf CPU und CUDA bei Kontext 48 und 512 gemessen. CUDA benötigte
bei Kontext 512 und 2.120 Parametern 1,644 Sekunden für drei Updates,
die CPU 0,629 Sekunden. Der CPU-Vorteil dieses kleinen seriellen
Trainingslaufs bleibt trotz des schnelleren CUDA-Attention-Kernels
bestehen. Siehe `Nerva_Tokens/docs/benchmarks/architecture-prose.md`.

Der gepackte CUDA-Backbone beschleunigt das vollständige Training
mit LayerNorm und Attention um 1,45× bis 2,14× gegenüber serieller
CUDA-Ausführung im selben Build. Die vier gemessenen Formen
liegen bei Kontext 48 oder 512 und 572 oder 2.120 Parametern.
Die CPU war bei allen vier Formen weiterhin schneller.

Attention-BPTT sammelt die Readout-Zeilen jeder Sequenz und
normalisiert sie in einem gemeinsamen Aufruf. Auch die
Rückwärtsrechnung der Normalisierung läuft zeilenweise in
einem gemeinsamen Aufruf. Nur beaufsichtigte Positionen
erhalten eine Projektion auf Logits. Der LayerNorm-Pfad wurde
mit finiten Differenzen und mit gepackter CUDA-Ausführung bei
ungleichen Sequenzlängen geprüft.

Die Skalierungsmessung des vollständigen Attention-Trainings
umfasst jetzt bis zu 1.536 Neuronen und 33.080 Parameter.
Bei Kontext 512 benötigten zwei Updates im Median 6,472 s
auf einem CPU-Kern und 6,512 s auf gepacktem CUDA. Die serielle
CPU-Inferenz blieb bei allen sechs gemessenen Formen schneller.
Ein systematischer Gerätewechselpunkt ist in diesem Bereich
noch nicht belegt.

Checkpoint-Replay steht auch für Attention-BPTT zur Verfügung.
Der erste Durchlauf speichert Readout-Zeilen und Replay-Punkte.
Die gemeinsame Attention berechnet die Readout-Gradienten über
die gesamte Sequenz. Anschließend rekonstruiert der Backbone
jeweils ein Segment in umgekehrter Reihenfolge. Rekurrente
Gradienten und Attention-Gradienten überschreiten die
Segmentgrenzen. Damit schrumpft das gleichzeitig benötigte
Backbone-Schrittprotokoll. Die Readout-Zeilen und das
Attention-Fenster benötigen weiterhin Speicher.
Bei 384 Neuronen und Kontext 512 sank der maximale Prozess-RSS
mit 32er-Segmenten von 94,86 auf 12,89 MiB. Zwei Updates
dauerten im Median 2,097 statt 1,602 s. Alle drei Testverluste
stimmten auf sechs Dezimalstellen überein.

Beim Replay begrenzt dieselbe Segmentlänge auch die Zahl der
gleichzeitig ausgewerteten Attention-Queries. Je Query-Block
werden nur Keys und Values aus dem erreichbaren Fenster in die
Operation gegeben. Beiträge zu früheren Zeilen werden über die
Blöcke hinweg summiert. Bei Segmentlänge (S) und Fensterbreite
(W) enthält die Aufzeichnung höchstens (S W)
Wahrscheinlichkeiten pro Sequenz. Die Projektionen und ihre
Gradienten bleiben linear in der Sequenzlänge gespeichert.
Die Reihenfolge der Gleitkomma-Reduktion kann sich beim Wechsel
der Segmentlänge ändern.

Für F19 lässt sich der gemeinsame Backbone auf die Auswirkungen
einer INT8-Rundung seiner Synapsenmagnituden prüfen. Jede
nichtleere Eingangszeile erhält eine eigene Skala. Die gerundeten
Werte werden als FP32 in den Graphen zurückgeschrieben, sodass
Sensory und Token dieselbe Graphoperation verwenden können.
Token erstellt dafür eine Inferenzkopie. Der vorhandene
Inferenzexport kann diese Kopie speichern und erneut laden.
Ein komprimierter Backbone-Speicher und ein INT8-Kernel für
Synapsen bleiben offen.
Im Prosa-Versuch mit bis zu 1.536 Neuronen stimmten mindestens
99,51 Prozent der Top-1-Vorhersagen überein. Die größte absolute
Testverluständerung lag bei 0,000683 Nats pro Zeichen.

Archivversion 9 ergänzt einen optionalen komprimierten
Synapsenblock. Er kodiert eine Magnitude pro Synapsen-ID und
eine Skala pro nichtleerer Eingangszeile. Der Block ersetzt
die FP32-Magnituden im Parametervektor des Inferenzarchivs.
Der Topologiedatensatz behält sein bisheriges Format.
Beim Laden werden die Gewichte anhand der Synapsen-IDs
rekonstruiert. Version 9 lässt sich mit komprimiertem
Embedding und Readout kombinieren. Die Laufzeit lädt
Synapsenmagnituden weiterhin in FP32.

Der iterative Inferenzpfad lädt bei Archivversion 9 die
Kantenamplituden als kompakte INT8-Codes mit FP32-Skalen.
Die gemeinsame Host-Aggregation rekonstruiert jede verwendete
Amplitude und behält Polarität, Dämpfung und Routing bei.
Der neuronale Übergang kann anschließend auf CPU oder CUDA
laufen. Der Graph selbst behält seine FP32-Magnituden.
Die FP32-Ansicht der Kantenamplituden wird nur bei Bedarf für
Diagnostik materialisiert. Kleine Graphen behalten den dichten
Puffer, falls die INT8-Repräsentation größer ausfallen würde.

Im vollständigen CPU-Inferenzbenchmark benötigt der kompakte
Amplitudenpuffer bei 96 bis 1.536 Neuronen 62,5 Prozent weniger
Speicher. Der Durchsatz liegt 11,6 bis 15,3 Prozent unter
dem dicht gespeicherten, identisch gerundeten Vergleich.
Die Testlogits stimmen exakt überein.

Die kompakte Laufzeitkodierung enthält jetzt das Vorzeichen
des präsynaptischen Neurons bereits im INT8-Code. Im
ungedämpften Fall entfällt die Multiplikation mit dem
Polaritätsfaktor. Ein Test prüft erregende und hemmende
Amplituden mit und ohne räumliche Dämpfung gegen den dichten
Pfad. Der gemessene CPU-Durchsatzabstand lag in der Wiederholung
bei 11,2 bis 12,8 Prozent.

Der optionale CUDA-Backendpfad kann kompakte Synapsen auch
auf dem Gerät aggregieren. Statische Daten werden pro
unveränderter Kantentabelle hochgeladen und wiederverwendet.
Je Zielzeile addiert ein Thread die Eingänge in der bisherigen
Reihenfolge. Routing, externe Eingaben und die Veröffentlichung
des Zustands bleiben unter Kontrolle der Runtime. Aktivierung
über `use_cuda_with_compact_synapse_aggregation` gilt für
kontinuierliche Inferenz ohne Schrittprotokoll. Aufgezeichnete
Schritte verwenden weiterhin den Host-Pfad.

Der optionale Gerätepfad verbindet inzwischen die INT8-Aggregation
und den kontinuierlichen Zellübergang in einem CUDA-Kernel.
Der Host berechnet Routing und Zufallswerte. Die Benchmarkwerte
für den Gerätepfad stiegen bei 1.536 Neuronen von 1.922 auf
2.175 Zeichen pro Sekunde. Die Host-Aggregation mit CUDA-Übergängen
erreichte im Wiederholungslauf 2.421 Zeichen pro Sekunde und
bleibt der Standard.

Für F14 formalisiert `NERVA_Math/Token/Stability/Attention.lean`
die Softmax auf einer endlichen, nichtleeren Menge sichtbarer
Keys. Die Wahrscheinlichkeiten summieren sich zu eins. Ein
gemeinsamer Score-Offset lässt die Verteilung unverändert.
Liegen der aktuelle Readout und alle sichtbaren Values
koordinatenweise in einem Intervall, liegt auch das gemischte
Ergebnis darin. Das gilt auch mit Positionsbias und gleitendem
Fenster, weil die Sätze beliebige Scores und sichtbare Mengen
zulassen.

Für dieselbe sichtbare Menge ist die Summe der absoluten
Wahrscheinlichkeitsänderungen höchstens `exp(2δ) − 1`, wenn
sich jeder Score um höchstens `δ` ändert. Eine weitere
Schranke überträgt diesen Fehler zusammen mit Value- und
Readout-Fehlern auf die Ausgabe. Die Sätze gelten für reelle
Arithmetik und eine feste sichtbare Menge pro Vergleich.

Die Beweise reichen bis zur Logit-Projektion. Änderungen von
Query, Key und Positionsbias ergeben über die skalierte
Skalarprodukt-Schranke ein Score-Budget. Zusammen mit Grenzen
für Value, Residual und Kopfparameter liefert das pro Logit
ein Fehlerbudget. Ein eindeutiger Gewinner bleibt erhalten,
wenn sein Abstand zu jedem Konkurrenten größer ist als die
Summe der beiden Fehlerbudgets. Die Budgets gelten für einen
einzelnen Inferenzvergleich auf einem festen Fenster. Ihre
Anwendung auf einen numerischen Lauf setzt bekannte
Fehlergrenzen für dessen Eingaben und Parameter voraus.

Der Synapsen-INT8-Benchmark wertet das Logit-Abstandskriterium
für einen unveränderten FP32-Ausgabekopf aus. Er misst die
maximale Koordinatenänderung der Readout-Features pro
Vorhersage und multipliziert sie je Token mit der L¹-Norm
der zugehörigen Kopfzeile. Ein ausreichend großer Abstand
muss gegen jeden Konkurrenten bestehen. Die Auswertung nutzt
f64 für den reell motivierten Test und prüft das Ergebnis
gegen die tatsächlich ausgegebenen FP32-Logits. Die
Feature-Abweichung wird aus beiden Läufen gemessen und
steht daher erst nach beiden Ausführungen fest.

Für einen unveränderten Ausgabekopf beweist Lean auch eine
paarweise Schranke. Für Gewinner `u` und Konkurrenten `v`
wird je Koordinate `j` das gemessene Feature-Budget
`ε_j` mit `|w_uj − w_vj|` multipliziert und dann summiert.
Gleiche Gewichtsanteile des Kopfes fallen so bereits vor
der Abschätzung weg. Lean zeigt, dass dieses Budget nie
größer als die Summe der beiden uniformen Kopf-Budgets ist,
wenn die ursprüngliche uniforme Grenze alle Koordinaten
abdeckt. Im INT8-Benchmark steigt die Abdeckung bei
1.536 Neuronen von 49,16 auf 89,80 Prozent.

`NERVA_Math/Token/Stability/Perturbation.lean` formalisiert,
wie lokale Abweichungen zwischen zwei rekurrenten Trajektorien
akkumulieren. Bei Übergangsgain `q < 1`, gleichem Anfangszustand
und einer konstanten lokalen Abweichung von höchstens `ε`
bleibt der Zustandsfehler unter oder gleich `ε/(1−q)`.
Die allgemeinere Rekursion berücksichtigt wechselnde Eingaben
und ein eigenes Fehlerbudget je Schritt. Bei Gain eins wächst
das konstante Budget linear.

Am jeweils gleichen Zustand begrenzt die gewichtete Zeilensumme
der Magnitudenabweichungen den Fehler im synaptischen Eingang,
wenn Gates und Aktivitäten beschränkt sind. Weitere Sätze
übertragen den Eingangsfehler auf Tanh, langsamen Zustand und
sigmoidales Update-Gate. Ein konkretes Backend-Budget erfordert
zusätzlich die Fehler von Rundung, Eingaben und gegebenenfalls
abweichenden Halting-Entscheidungen.

Die Runtime berechnet für Graphen mit identischer Topologie
und kontinuierlicher Dynamik ein reell motiviertes
Störungsbudget aus den absoluten Magnitudenänderungen pro
Eingangszeile. Token prüft zusätzlich gleiche Embeddings,
festes Halting und denselben Zufallsstrom. Das Budget wird
je synchronem Schritt fortgeschrieben. Die Prosa-Messung
vergleicht es gegen die beobachtete Aktivitätsabweichung
und überträgt es über die kalibrierte Zentrierung bis zum
Logit-Abstandstest. Die Diagnose modelliert die
Gleitkomma-Rundung der Laufzeit nicht.

Eine weitere Diagnose berechnet die signierte Eingangsdifferenz
entlang der FP32-Referenztrajektorie. Sie verwendet für beide
Gewichtssätze die Aktivitäten und Gates aus dem Referenzschritt.
Die Fehlersummen einer Eingangszeile können sich dadurch
aufheben. Die Differenz zwischen den Trajektorien wird mit
dem Gain des gerundeten Backbones fortgeschrieben. Lean
bestätigt diese Zerlegung. Das Verfahren benötigt die
INT8-Gewichte, aber keine Aktivitäten des INT8-Laufs.
Im Prosa-Versuch sinkt das maximale Aktivitätsbudget je
Lauf um einen Faktor von 7,09 bis 8,64.

Das koordinatenweise Fehlerbudget schreibt Aktivitätsabweichungen
und Abweichungen des langsamen Zustands für jedes Neuron einzeln
fort. Die Rechnung nutzt die Verbindungsstruktur sowie Aktivitäten
und Routing-Gates der FP32-Referenz. Im Token-Readout berücksichtigt
sie bei der kalibrierten Zentrierung den Koeffizienten
`1 - 1/d` der eigenen Koordinate. Lean beweist die lokalen
Schranken für gegatete Signalübertragung und Zentrierung.
Bei 1.536 Neuronen steigt der Anteil bestandener Top-1-Abstandstests
von 0,80 % auf 52,35 %. Die Diagnose gilt für die unterstützten
stetigen Routing-Varianten und modelliert Übergänge in reeller
Arithmetik.

Die Zentrierung lässt sich direkt in die Differenz der beiden
Kopfzeilen ziehen. Dadurch bleibt die gemeinsame Mittelwertkorrektur
bis zur Berechnung der Logit-Abweichung erhalten. Lean beweist
diese Schranke für beliebige zeilenweise Aktivitätsbudgets. Bei
1.536 Neuronen bestehen damit 72,70 % der Vorhersagen den
Abstandstest.

Die lokale Schranke nutzt außerdem den aufgezeichneten
Referenzwert jeder Routing-Kante. Der Quellaktivitätsfehler
wird mit höchstens `min(1, Referenz-Gate + Gate-Fehler)`
gewichtet. Lean bestätigt den Ausdruck für reelle Arithmetik.
Bei 1.536 Neuronen steigt der Anteil bestandener
Top-1-Abstandstests dadurch von 72,70 % auf 86,35 %.

Für Sparse-Routing mit positiver Schwelle gibt es ein separates
koordinatenweises Fehlerbudget. Eine im Referenzlauf abgeschaltete
Kante kann höchstens die Schwelle plus den Fehler ihres Roh-Gates
erreichen. Bei einer offenen Kante berücksichtigt das Budget
den möglichen Abfall auf null. Ein zyklischer Integrationstest
erzwingt den Wechsel in beide Richtungen. Token kann diese
Diagnose für feste Iterationstiefe aufrufen.

Für Routing mit Eingangsbudget berechnet die Diagnose zusätzlich
Intervalle für die Gates vor der Auswahl. Ist das Budget ausgeschöpft
und liegt die Untergrenze aller gewählten Gates über der Obergrenze
aller ausgelassenen Gates, bleibt die Rangfolge zwischen beiden Gruppen
erhalten. Lean beweist diese paarweise Ordnung. Überlappen die
Intervalle, berücksichtigt die Diagnose mögliche Kantenwechsel.
Ein zyklischer Integrationstest prüft das Fehlerbudget nach jedem
Schritt, in beiden Vergleichsrichtungen und mit tatsächlich
wechselnder Top-1-Kante. Für hartes Routing gibt die Runtime
weiterhin keine globale Kontraktionsschranke aus.

Der F20-Modus `prose-synapses-top-k` prüft das Fehlerbudget
an drei trainierten Modellgrößen mit vier Kanten pro Zielneuron.
Bei 1.536 Neuronen unterscheidet sich die Kantenauswahl an
99,82 % der Testpositionen. Die gemessenen Top-1-Vorhersagen
stimmen an 99,29 % der Positionen überein. Alle gemessenen
Aktivitäts- und Readout-Abweichungen liegen innerhalb des
Budgets mit Prüftoleranz. Für den Top-1-Nachweis bleibt das
Budget bei 384 und 1.536 Neuronen in diesem Versuch zu weit.

Die verfeinerte Top-k-Diagnose bestimmt für jede Kante, wie
viele Konkurrenten sicher oder möglicherweise vor ihr liegen.
Damit lassen sich einzelne Kanten auch bei überlappenden
Intervallen derselben Zielzeile sicher zuordnen. Die Rechnung
berücksichtigt den Vorrang kleinerer Synapsen-IDs bei
Gleichstand. Lean beweist die untere und obere Grenze für
die Zahl vorrangiger Kanten.
Mit Rangschranken pro Kante bestehen im Prosa-Benchmark
377 von 2.256 Vorhersagen bei 1.536 Neuronen den
Abstandstest. Die Diagnose verwendet einen im Benchmark
geprüften numerischen Puffer für Gate-Intervalle.

Eine weitere Schranke nutzt die Zahl der noch freien Plätze pro
Zielneuron. Sicher ausgewählte Kanten verbrauchen jeweils einen
Platz. Von den übrigen möglichen Kanten gehen je Richtung höchstens
so viele vorzeichenbehaftete Beiträge ein, wie Plätze frei sind.
Die Runtime nimmt das engere Ergebnis aus dieser Zeilenschranke
und der Summe einzelner Kantenfehler. Lean bestätigt die Abschätzung
über die größten Beiträge für reelle Arithmetik.

Positive untere Gate-Grenzen garantieren außerdem, dass eine
Mindestzahl von Plätzen belegt wird. Die Zeilenschranke verwendet
die Beiträge für diese Mindestbelegung mit ihrem Vorzeichen.
Erst bei darüber hinaus möglichen Plätzen darf sie den Beitrag
als null ansetzen. Lean bestätigt den Vergleich gleich großer
Mengen auch für vorzeichenbehaftete Beiträge.

Für F07 stellt das Tensor-Modul eine wiederverwendbare
RoPE-Frequenztabelle bereit. Eine Streaming-Session erstellt
sie einmal und nutzt sie für alle Query- und Key-Zeilen.
Das Sequenztraining verwendet dieselbe Tabelle für beide
Projektionen und ihre Rückwärtsrechnung. Im CPU-Mikrobenchmark
mit Einzelzeilen der Breite 128 sank der Median von 1,42 auf
0,91 Mikrosekunden pro Rotation. Gemessen wurden sieben
Durchgänge mit je 30.000 Rotationen pro Variante auf einem
logischen Kern. Die Zeit bezieht sich auf die Positionsoperation.

Die Streaming-Attention hält Keys und Values in einem
zeilenorientierten Ringpuffer. Die CPU verarbeitet die beiden
chronologischen Abschnitte direkt und verwendet Punktzahl- und
Ausgabepuffer wieder. Relativer Positionsbias und Reihenfolge der
Summation folgen weiter dem zusammenhängenden Referenzpfad.
CUDA lädt den physischen Ringpuffer direkt und bildet die
chronologische Reihenfolge im Kernel über den Index der ältesten
Zeile ab. Damit entfallen bei umgebrochenem Fenster zwei
Host-Zusatzpuffer samt Umsortierung. Streaming-Sessions halten
Keys und Values inzwischen im Gerätespeicher. Pro Token werden
nur Query und die beiden neuen Projektionszeilen übertragen.
Der Positionsbias und die CUDA-Arbeitspuffer bleiben während
der Session auf dem Gerät. Ein CUDA-Test vergleicht die Ausgabe
beim Füllen und nach mehreren Umläufen bitgenau mit chronologisch
angeordneten Eingaben.

Auf einer RTX 3060 sank der Median für die CUDA-Attention
bei Breite 64 und Fenstergröße 1.024 von 411,90 auf
336,96 Mikrosekunden je Schritt. Verglichen wurden das erneute
Hochladen des vollen Ringpuffers und der geräteresidente Cache.
Die Messung umfasst sieben Durchgänge mit je 256 Schritten bei
bereits gefülltem Cache. Der Backbone bleibt außerhalb der Messung.

Ein CPU-Mikrobenchmark mit einer Query, Breite 64 und relativer
Positionskorrektur vergleicht den Ringpuffer mit Auswertung über
ein zusammenhängendes Fenster samt Trainingsprotokoll. Bei
Fenstergröße 1.024 sank der Median von 80,65 auf 74,20 Mikrosekunden
pro Schritt. Gemessen wurden sieben Durchgänge mit je 1.024
Schritten auf einem logischen Kern. Die Messung umfasst Cache
und Attention. Der Backbone und die Logit-Projektion liegen
außerhalb dieses Mikrobenchmarks.

Der CUDA-Sitzungscache reserviert anfangs höchstens 16
Zeilen. Die Kapazität verdoppelt sich bei Bedarf bis zum
konfigurierten Fensterlimit. Bei einer Vergrößerung bleiben
die Projektionen auf dem Gerät und werden dort in die neuen
Puffer kopiert. Für ein Fenster mit 1.024 Positionen bei
Key- und Value-Breite 64 sinkt der anfängliche Speicherbedarf
der drei vom Fenster abhängigen Puffer von 520 KiB auf
8,125 KiB. Query, Bias und Ausgabepuffer sind in diesen
Angaben ausgeklammert. Tests prüfen das Wachstum, die Ausgabe
nach mehreren Umläufen und eine kurze Sitzung mit einem
konfigurierten Fenster für 1.048.576 Positionen.

Ab 128 sichtbaren Zeilen verteilt der CUDA-Streaming-Pfad
die unabhängigen Key-Punktzahlen über mehrere Warps. Der
zweite Kernel verwendet die bisherigen Softmax-Reduktionen
sowie die bisherige Summationsreihenfolge für Values. Beim
direkten Vergleich mit dem bisherigen geräteresidenten Cache
auf einer RTX 3060 sank der Median bei Breite 64 und 1.024
Kontextpositionen von 337,72 auf 192,92 Mikrosekunden je Schritt.
Beide Varianten wurden mit gefülltem Cache über sieben
Durchgänge mit je 256 Schritten geprüft. Die isolierte
Messung umfasst Cache und Attention. Tests vergleichen den
neuen Pfad nach dem Füllen und dem Umlauf mit chronologisch
sortierten CUDA-Eingaben.

Der F20-Modus `prose-device-inference` misst den vollständigen
Token-Pfad aus demselben trainierten Checkpoint auf CPU und CUDA.
Bei Kontext und Fenster 512 erhöht die parallele Key-Auswertung
den CUDA-Durchsatz je nach Modellgröße um 8,2 bis 20,8 Prozent.
Die CPU bleibt auf der gemessenen Hardware bei allen drei
Größen schneller.

Der F20-Modus `prose-edge-budget` vergleicht Breite,
Verbindungsgrad und Iterationstiefe bei gleichen
Backbone-Kantenbesuchen. Bei 12.288 Besuchen pro Zeichen
reduzierte die Variante mit 192 Neuronen und acht Schritten
die Parameterzahl von 8.312 auf 4.184 und den Medianverlust
von 3,0667 auf 2,8526 gegenüber der Variante mit 384 Neuronen
und vier Schritten. Der parameternah zum Vier-Schritt-Modell
gewählte Transformer erreichte 2,8432 bei erheblich kürzerer
Trainingszeit. Der Vergleich gilt für 16 Updates und einen
festen Dokumentationssplit.

Bei gleichem CPU-Zeitbudget und Validierung zur Checkpoint-Auswahl
ändert sich die Rangfolge im größeren Kantenbudget. In diesem
Versuch erzielt NERVA mit 384 Neuronen und vier Schritten den
Medianverlust 2,7887. Das Modell mit 192 Neuronen und acht
Schritten erreicht 2,8266. Beim kleineren Budget erreicht
das Modell mit 48 Neuronen und acht Schritten 2,7079 und
liegt unter allen verglichenen Varianten. Diese Messungen
stützen eine vom Trainingsprotokoll abhängige Wahl der
Iterationstiefe.
