# Differentialrechnung

Eine interaktive Streamlit-App mit zwei Seiten:

- **Taylor-Entwicklung:** Funktion, Entwicklungspunkt und Ordnung wählen und
  das Taylorpolynom direkt mit der Funktion vergleichen.
- **Newton-Verfahren:** Startwert wählen, die Newton-Schritte einzeln
  ausführen und die Folge der Näherungen beobachten.

Die Diagramme lassen sich mit dem Mausrad zoomen und durch Ziehen verschieben.

## Starten (Windows / PowerShell)

Im Repository-Hauptordner:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\differentialrechnung_app\requirements.txt
streamlit run .\differentialrechnung_app\app.py
```

Danach öffnet Streamlit die App normalerweise automatisch im Browser. Falls PowerShell die Aktivierung blockiert, führe einmal in derselben PowerShell aus:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

und wiederhole dann die Aktivierung.

## Unterstützte Eingaben

- Potenzen: `x^2`, `x^(1/2)`
- Exponentialfunktion: `exp(x)`, `e^x`
- Logarithmen: `ln(x)`, `log(x)`
- Trigonometrie: `sin(x)`, `cos(x)`, `tan(x)`
- Wurzel: `sqrt(x)`
- Implizite Multiplikation: `2x + 1`
