# Laufzeit der Sliding-Causal-Attention

`attention_profile` misst Vorwärts- und Rückwärtsrechnung mit
relativem Abstandsbias. Beide Varianten sehen dieselben synthetischen
Query-, Key-, Value- und Gradiententensoren. Jeweils die zweite
Sequenzhälfte liefert Query-Zeilen. Die Fensterbreite beträgt 72.
Das Profil umfasst die Pufferallokation und beim CUDA-Backend auch
die Transfers zwischen Host und GPU. Der Einzelabfragepfad
materialisiert die Gradienten je Fenster. Die zusätzliche
Reduktion über Fenster ist in seiner Messzeit nicht enthalten.

Pro Kombination werden beide Varianten einmal aufgewärmt.
Anschließend werden sieben gepaarte Messungen in wechselnder
Reihenfolge ausgeführt. Die Tabelle gibt die Mediane an. Gemessen
wurde im Release-Build auf einem logischen Kern eines AMD Ryzen 9
7900X und einer NVIDIA GeForce RTX 3060.

~~~bash
cargo build --manifest-path NERVA/Cargo.toml --offline --locked --release --example attention_profile --features tensor,cuda
for width in 24 96
do
  taskset -c 0 NERVA/target/release/examples/attention_profile cpu "$width"
  taskset -c 0 NERVA/target/release/examples/attention_profile cuda "$width"
done
~~~

Die Messung betrifft die Attention-Operation. Backbone-Ausführung,
Readout und Optimierer liegen außerhalb der Zeitmessung.

| Sequenzlänge | Breite | CPU einzeln | CPU gemeinsam | CUDA einzeln | CUDA gemeinsam |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 24 | 0,560 ms | 0,271 ms | 38,148 ms | 1,082 ms |
| 512 | 24 | 2,191 ms | 1,099 ms | 141,333 ms | 3,163 ms |
| 2.048 | 24 | 8,773 ms | 4,421 ms | 570,411 ms | 12,502 ms |
| 128 | 96 | 1,331 ms | 0,724 ms | 114,771 ms | 3,965 ms |
| 512 | 96 | 5,436 ms | 3,041 ms | 458,679 ms | 11,976 ms |
| 2.048 | 96 | 21,760 ms | 12,679 ms | 1.834,890 ms | 47,901 ms |

Die gemeinsame Aufzeichnung beschleunigt die Operation auf der
CPU um den Faktor 1,72 bis 2,06 und auf CUDA um den Faktor
28,95 bis 45,63. In allen sechs Konfigurationen hat der
gemeinsame CPU-Pfad die geringste gemessene Laufzeit.
[Ungekürzte Messwerte](sliding-attention.csv)

## CUDA mit einem Warp je Zeile

Die CUDA-Kernels verteilen Score-, Softmax- und Feature-Berechnungen
einer Zeile auf die 32 Threads eines Warps. Die Wiederholungsmessung
verwendet denselben Befehl, dieselbe Hardware und dieselben Formen.
Die CPU wurde im selben Durchlauf erneut gemessen. Alle Zeiten
sind in Millisekunden und beziehen sich auf die gemeinsame
Sliding-Causal-Operation.

| Sequenzlänge | Breite | CPU erneut | CUDA vorher | CUDA mit Warps | CUDA-Beschleunigung |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 24 | 0,185 | 1,082 | 0,165 | 6,56× |
| 512 | 24 | 0,768 | 3,163 | 0,377 | 8,39× |
| 2.048 | 24 | 3,509 | 12,502 | 1,102 | 11,34× |
| 128 | 96 | 0,712 | 3,965 | 0,335 | 11,84× |
| 512 | 96 | 3,078 | 11,976 | 0,880 | 13,61× |
| 2.048 | 96 | 12,521 | 47,901 | 3,020 | 15,86× |

Die gemeinsame CUDA-Ausführung war bei allen sechs Formen schneller
als die im selben Durchlauf erneut gemessene CPU-Ausführung. Bei
128 Positionen und Breite 24 betrug der Abstand nur rund 0,02 ms.
[Messwerte der Wiederholung](sliding-attention-warps.csv)
