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
| `compute::cuda` | GPU-Berechnungen | Experimentelles Neuronen-Backend vorhanden, Tensor-Kernels entwickeln |
| `math` | Mathematische Hilfsfunktionen | Vorhanden |
| Normalisierung | RMSNorm und LayerNorm | Offen |
| Attention | Allgemeine Kontextoperationen | Offen |
| Stochastik | Rauschen und Wahrscheinlichkeiten in der Token-Dynamik | Offen |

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
| F02 | Integration in `IterativeExecution` | Aktueller Abschnitt |
| F03 | Parametervalidierung und Zustandsverwaltung | Aktueller Abschnitt |
| F04 | Exakte lokale Gradienten und BPTT | Aktueller Abschnitt |
| F05 | Trainierbare neuronale Parameter | Aktueller Abschnitt |
| F06 | Tensoroperationen und Normalisierung | Offen |
| F07 | Attention und Positionsoperationen | Offen |
| F08 | Erweiterte neuronale Dynamik und Gates | Offen |
| F09 | Stochastische Dynamik | Offen |
| F10 | Dynamisches Routing und Neuronenwiederverwendung | Offen |
| F11 | Gradientenbasierte Neurogenese | Offen |
| F12 | Strukturplastizität und Pruning | Offen |
| F13 | Integration der Trainingsphasen | Offen |
| F14 | Mathematische Stabilitätsbedingungen | Offen |
| F15 | Skalierungsfunktionen und Parameterkalibrierung | Offen |
| F16 | GPU-Tensor-Kernels | Offen |
| F17 | Batching und parallele Ausführung | Offen |
| F18 | Checkpoints und Modellexport | Offen |
| F19 | Quantisierung und Inferenzoptimierung | Offen |
| F20 | Benchmarks und Architekturvergleiche | Offen |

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

## 9. Zuständigkeit von NERVA Token

Token verantwortet Tokenizer, Kontextfenster, Sprachmodellarchitektur,
Trainingsdaten, Token-Generierung und sprachspezifische Evaluierung.
Das Framework stellt die dazu benötigten allgemeinen neuronalen und
numerischen Operationen bereit.

## 10. Aktueller Abschnitt F02–F05

| Paket | Stand und Arbeit für den Abschluss |
| --- | --- |
| F02 | Die [iterative Runtime](../src/runtime/iterative/execution.rs) verwendet bereits den gemeinsamen Graph. Den [kontinuierlichen Kern](../src/core/continuous.rs) in den iterativen Schritt integrieren und an einem zyklischen Netz prüfen. |
| F03 | Iterative Konfiguration und Schrittzustand sind vorhanden. Kontinuierliche Parameter und Zustandsübergänge validieren sowie Reset und Zuordnung bei Topologieänderungen prüfen. |
| F04 | Die [Straight-Through-Referenz](../src/training/reference.rs) differenziert Aggregation und Routing und reicht den Gradienten durch die Zelle weiter. Die lokalen Ableitungen des kontinuierlichen Schritts in die Rückwärtsrechnung über mehrere Schritte (BPTT) übernehmen und gegen finite Differenzen prüfen. |
| F05 | [Gradientenpuffer](../src/training/gradients.rs) und [Optimizer](../src/training/optimizer.rs) sind vorhanden. Trainierbare kontinuierliche Neuronenparameter an Gradienten, Optimizer und Checkpoints anbinden und einen vollständigen Trainingsschritt im Token-Pfad verifizieren. |

Tensoroperationen, Normalisierung und Attention folgen auf diese Grundlage.
