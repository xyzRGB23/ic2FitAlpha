# ic2FitAlpha

Hier ist eine passende **GitHub-README.md** für dein Skript:


# Sigmoidaler Fit für Wärmeübergangskoeffizienten

Python-GUI zur Auswertung experimenteller Messdaten für den Wärmeübergangskoeffizienten `α` in Abhängigkeit von der Strömungsgeschwindigkeit `u`. 

## Funktion

Das Skript führt einen sigmoidalen Fit der Form

```math
\alpha(u) = \frac{a}{1 + \exp\left(-\frac{u-c}{b}\right)} + d
````

durch.

Dabei beschreibt `c` den Wendepunkt der Funktion. Der Parameter `b` beschreibt die Steilheit des Übergangs, `a` die Amplitude und `d` den unteren Grenzwert.

## Features

* GUI mit einfachem Texteingabefeld
* direkte Eingabe ganzer Tabellen im Format `u alpha`
* automatische Erkennung der Tabellenlänge
* Unterstützung von Dezimalkomma
* automatische Sortierung der Messwerte nach `u`
* sigmoidaler Fit mit `scipy.optimize.curve_fit`
* automatische Diagrammskalierung
* Ausgabe der Fitparameter mit Standardfehlern
* Ausgabe von Wendepunkt, Residual Standard Error und R²
* integrierte Beispieldatensätze für Seesand und Al₂O₃

## Eingabeformat

Messwerte können direkt in folgendem Format eingefügt werden:

```text
u	alpha
0,014030188	129,0576286
0,017537735	141,4920223
0,026306602	136,3406137
0,03507547	140,2555127
0,043844337	139,2127208
0,052613204	186,619046
0,070150939	248,8253947
0,087688674	291,8043265
0,105226409	309,9163192
```

Die Kopfzeile wird automatisch ignoriert. Spalten können durch Tabulatoren, Leerzeichen oder Semikolons getrennt sein.

## Installation

Benötigt wird Python 3 mit den Paketen:

```bash
pip install numpy scipy matplotlib
```

`tkinter` ist bei den meisten Python-Installationen bereits enthalten. Falls es unter Linux fehlt:

```bash
sudo apt install python3-tk
```

## Start

```bash
python py_fit.py
```


## Lizenz

Dieses Projekt kann frei für Studium, Auswertung und Protokollerstellung verwendet werden.
