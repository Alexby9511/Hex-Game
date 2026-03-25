# Proyecto IA - Jugador Autónomo para HEX

## Enfoque general
La clase `SmartPlayer` implementa una estrategia de búsqueda adversarial con control de tiempo, diseñada para tomar decisiones fuertes sin exceder el límite de cómputo por jugada.

## Arquitectura de decisión
El proceso de selección de jugada se organiza en capas:

1. **Táctica inmediata**
   - Detecta jugada ganadora en un turno.
   - Si no existe, detecta y bloquea victoria inmediata rival.

2. **Generación de candidatos relevantes**
   - Celdas de frontera (adyacentes a fichas ya colocadas).
   - Celdas sobre rutas críticas estimadas de conexión (propias y rivales).

3. **Filtro defensivo previo**
   - Evalúa, para cada candidato raíz, el nivel de amenazas forzantes que deja al oponente.
   - Prioriza movimientos que minimizan ese riesgo.

4. **Búsqueda principal**
   - **Minimax** con **poda alpha-beta**.
   - **Profundización iterativa** hasta agotar presupuesto temporal.
   - Reordenamiento de movimientos entre iteraciones para mejorar eficiencia de poda.

## Heurística de evaluación
La función de evaluación combina criterios estratégicos de HEX:

- **Distancia de conexión** propia y rival (mediante Dijkstra sobre el grafo hexagonal).
- **Span de componentes** (progreso de grupos sobre el eje objetivo).
- **Fuerza estructural** (cohesión local de grupos).
- Penalización adicional a posiciones que permiten amenazas forzantes rivales.

## Optimización de rendimiento
- **Tabla de transposición** para reutilizar evaluaciones de estados repetidos.
- **Caché de distancias** para evitar recomputar rutas equivalentes.
- Ancho de búsqueda y profundidad ajustados por fase y densidad del tablero.
- Presupuesto temporal dinámico con tope seguro por jugada.

## Modelación del tablero
- Se usa matriz `N x N`.
- IDs de jugador: `1` y `2`.
- Vecindad hexagonal en layout **even-r**.

## Restricciones del enunciado
- Hereda de `Player`.
- Implementa `play(self, board: HexBoard) -> tuple`.
- No realiza lectura/escritura de archivos ni acceso a red durante la decisión.
- No requiere dependencias externas.
