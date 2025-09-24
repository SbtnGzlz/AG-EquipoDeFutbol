# GA Team Lineup — Selección de Equipo con Algoritmo Genético

Proyecto educativo: un Algoritmo Genético que busca seleccionar el mejor equipo de fútbol (11 jugadores) bajo un presupuesto, optimizando ataque + defensa + química.

## Contenido del repositorio
- `ga_team_lineup_trazabilidad_with_parents_mutation_is_pool_show_actual_parents.py`  
  Script principal — implementación del algoritmo genético con visualización paso-a-paso.
- `requirements.txt`  
  Dependencias mínimas para ejecutar el proyecto.
- `.gitignore`  
  Ignora archivos de entorno, caché y configuración del IDE.
- `README.md`  
  Este archivo.

## Requisitos
- Python 3.11+ (probado hasta Python 3.13; si usas 3.13 asegúrate de instalar versiones recientes de numpy y matplotlib)
- pip

Instalar dependencias:

```bash
python -m venv .venv          # opcional pero recomendado
source .venv/bin/activate     # Linux/macOS
.venv\Scripts\activate        # Windows

pip install -r requirements.txt
