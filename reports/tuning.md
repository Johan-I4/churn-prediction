## Ajuste de los modelos de árboles

Búsqueda aleatoria de 20 combinaciones por modelo, solo con train. Después, los modelos se comparan en 10 folds nuevos, iguales para todos.

| Modelo | AUC sin ajustar | AUC ajustado | Diferencia contra la logística | p (Nadeau-Bengio) |
|---|---|---|---|---|
| Regresión logística | 0.8490 | – | – | – |
| Random Forest | 0.8446 | 0.8473 | -0.0017 | 0.26 |
| Gradient Boosting (HistGB) | 0.8358 | 0.8497 | +0.0007 | 0.65 |

Hiperparámetros elegidos:

- **Random Forest:** `min_samples_leaf=20`, `max_features=sqrt`, `max_depth=6`
- **Gradient Boosting (HistGB):** `l2_regularization=1.051`, `learning_rate=0.03574`, `max_iter=100`, `max_leaf_nodes=8`, `min_samples_leaf=100`
