# Cauce en MiniGolfo

Cauce combina dos formas de predecir el siguiente token. Un Transformer propone una distribución sobre el vocabulario. Un puntero reparte probabilidad entre los tokens ya leídos del mismo documento. Una puerta aprendida mezcla las dos distribuciones. Si un nombre aparece varias veces, el puntero suma la masa de cada aparición.

## Cauce Léxico con caída en raíz · semilla 101

**1,0365 BPB ponderado a 500 M de tokens**, con el mismo modelo, datos, pasos y FLOPs que Cauce Léxico. Solo cambia la forma de la caída del learning rate en el último cuarto (pasos 15.000–20.000, en `optim.py`). En lugar de bajar en línea recta hasta el suelo de 0,03, la escala de Muon y AdamW sigue 1 − √t desde la que tenía en el paso 15.000. Baja deprisa al principio del tramo y pasa más pasos con un lr pequeño.

| Corte | ES | CA | GL | EU | Ponderado |
|---:|---:|---:|---:|---:|---:|
| 75 % (nuestra ejecución) | 0,9742 | 1,0832 | 1,1419 | 1,2597 | 1,0866 |
| 100 %, recta (nuestra ejecución) | 0,9354 | 1,0360 | 1,0917 | 1,1968 | 1,0391 |
| **100 %, raíz** | **0,9336** | **1,0334** | **1,0888** | **1,1933** | **1,0365** |

La ejecución se hizo en una RTX 5060 Ti con micro-lotes de 5 filas. Los primeros 15.000 pasos son idénticos en las dos recetas. Por eso los cortes del 10 al 75 % son los de nuestra ejecución de la receta original, y las variantes del último tramo se entrenaron reanudando su `resume.pt` del paso 15.000. Al terminar el tramo con la receta original se obtiene la misma puntuación que la ejecución completa en una validación propia: 0,947598 frente a 0,947576 en 1.024 filas del final del dataset, que no se usan para entrenar.

En esa validación propia la raíz da 0,944900 de media en dos ejecuciones, frente a 0,947587 de la recta, con un ruido entre repeticiones de 0,00002. Con la misma validación, terminar en coseno empeora (+0,0010), igual que subir el suelo a 0,1 (+0,0017). Bajarlo a 0 apenas cambia (+0,0002). El examen solo se usó para puntuar el modelo final.

## Cauce Léxico · semilla 101

**1,0387 BPB ponderado a 500 M de tokens.** Son 0,1301 BPB menos que el GPT-98M (−11,13 %) y 0,0074 menos que Cauce Libre con la misma semilla. El cambio combina memoria de pares, una puntuación de copia más concentrada, el tamaño del lote y la media de pesos. El resultado corresponde a la receta completa.

| Corte y pesos | ES | CA | GL | EU | Léxico | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_010.zip) | 1,1226 | 1,2575 | 1,3142 | 1,4609 | 1,2555 | 1,8543 | −0,5988 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_025.zip) | 1,0448 | 1,1702 | 1,2260 | 1,3614 | 1,1695 | 1,4128 | −0,2433 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_050.zip) | 1,0086 | 1,1235 | 1,1810 | 1,3056 | 1,1255 | 1,2650 | −0,1395 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_075.zip) | 0,9741 | 1,0838 | 1,1417 | 1,2594 | 1,0866 | 1,1976 | −0,1110 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/ck_100.zip) | 0,9351 | 1,0358 | 1,0909 | 1,1964 | 1,0387 | 1,1688 | −0,1301 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/results_ck_100.json) |

[Archivos de Léxico](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-lexico-s101) · [SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-lexico-s101/SHA256SUMS) · [Resumen](resumen_lexico.json)

En la entrada se combina el token actual con el anterior. Un hash del par selecciona una de 65.536 filas de 64 componentes. Una proyección y una puerta aprendida regulan la contribución del par. EOS reinicia el historial. En la salida se multiplica por 1,65 la puntuación del puntero antes del softmax.

El MLP baja a 2.176 unidades. Son 20.000 pasos de 25 filas. Muon usa 0,010 y un momento que sube de 0,85 a 0,95 en 100 pasos. AdamW usa 0,007 para la entrada, 0,006 para pares, 0,0014 para las demás matrices y 0,008 para escalas y puertas por cabeza, con β₂ = 0,96^0,25. El calentamiento dura 30 pasos. Cada checkpoint exporta el promedio móvil de los pesos con fracción nueva máx(1/paso, 0,005). La reanudación conserva también los pesos de entrenamiento y el estado del optimizador.

Son 97.989.712 parámetros y 293.969.136.000.000.000 FLOPs por 6 × N × D. Contando operaciones se indexan las dos tablas de entrada, se multiplica la salida completa y se suman 243.637.488.000.000.000 FLOPs de proyecciones y escalas, 27.867.648.000.000.000 de atención y copia, 25.367.150.592.000.000 de Muon y 5.887.382.720.000 de promedio e índices. Total de **296.878.173.974.720.000 FLOPs**.

Una H200, 1102,17 s de entrenamiento (0,3062 h de GPU), 453.650 tokens/s y 15,15 GiB asignados de pico al entrenador. Se usa el mismo entorno y bucle de evaluación de abajo.

```bash
python cauce/train.py --lexico --semilla 101 --micro 25
run=resultados/cauce-lexico/s101
```

La representación de pares se inspira en [Bigram Hash y SmearGate](https://github.com/openai/parameter-golf/blob/main/records/track_10min_16mb/2026-03-19_smeargate_orthoinit_muonwd/README.md) y el promedio móvil en [XSA y EMA](https://github.com/openai/parameter-golf/blob/main/records/track_10min_16mb/2026-03-20_11L_XSA4_EMA_Int6_MLP3x_WD04_1.1271/README.md). [Receta anterior con sus fuentes exactas](https://github.com/EduardGilM/parametro-golfo/tree/2bc06e2b3f5460c628b4a6c91e9e1dbe71f39c10/cauce).

## Cauce Libre · semilla 101

**1,0461 BPB ponderado a 500 M de tokens.** Mejora en 0,0304 BPB a Cauce con la misma semilla y en 0,1227 al GPT-98M (10,50 %). La comparación incluye cambios de modelo, optimizador y lote.

| Corte y pesos | ES | CA | GL | EU | Libre | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_010.zip) | 1,1968 | 1,3526 | 1,4090 | 1,5636 | 1,3438 | 1,8543 | −0,5105 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_025.zip) | 1,1095 | 1,2480 | 1,3081 | 1,4566 | 1,2463 | 1,4128 | −0,1665 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_050.zip) | 1,0668 | 1,1908 | 1,2502 | 1,3906 | 1,1930 | 1,2650 | −0,0720 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_075.zip) | 1,0065 | 1,1212 | 1,1821 | 1,3052 | 1,1243 | 1,1976 | −0,0733 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/ck_100.zip) | 0,9425 | 1,0414 | 1,0998 | 1,2043 | 1,0461 | 1,1688 | −0,1227 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/results_ck_100.json) |

[Archivos de Libre](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-libre-s101) · [SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-libre-s101/SHA256SUMS) · [Resumen](resumen_libre.json)

Cauce Libre separa la tabla de entrada de la proyección al vocabulario. Cada canal aprende cuánto mezclar del token anterior, con reinicio en EOS. En cada cabeza se resta a la atención su componente paralela al valor actual y se regula la salida con una puerta aprendida. Se mantienen los 12 bloques de Cauce y el puntero causal. Inspirado en [XSA](https://github.com/openai/parameter-golf/pull/478), [atención con puertas](https://arxiv.org/abs/2505.06708) y [mezcla con el token anterior](https://github.com/openai/parameter-golf/pull/1851).

Son 10.000 pasos de 50 filas. Muon usa 0,014 y alcanza su momento de 0,95 en 200 pasos. AdamW usa 0,01 para la entrada, 0,002 para salida y copia, 0,008 para escalas y puertas por cabeza, y β₂ = √0,96. El calentamiento dura 60 pasos y la caída lineal ocupa el último 45 %.

Se cuentan los 98.464.080 parámetros en 6 × N × D, que da 2,9539224 × 10¹⁷ FLOPs. El cálculo por operaciones descuenta la tabla de entrada indexada y cuenta la salida completa. Suma 257.643.504.000.000.000 de proyecciones y escalas, 27.867.648.000.000.000 de atención y copia y 13.408.351.027.200.000 de Muon. El total estimado es **298.919.503.027.200.000 FLOPs**.

Una H200, 1.012,39 s (0,2812 h de GPU), 493.883 tokens/s y 28,85 GiB asignados como máximo al entrenador, con el mismo cronómetro que Cauce. Para repetirlo, usa el entorno y el bucle de evaluación de abajo con estos cambios.

```bash
python cauce/train.py --libre --semilla 101 --micro 50
run=resultados/cauce-libre/s101
```

## Cauce original · semilla 101

[Versión exacta de esta primera receta](https://github.com/EduardGilM/parametro-golfo/tree/3da489b1836d6a141328f63d3aec79bf53a3ee0d/cauce) · [Otras semillas y repetición del examen](https://github.com/cervanteslabs/parametro-golfo/pull/37)

**1,0765 BPB ponderado a 500 M de tokens.** La diferencia frente al [GPT-98M de referencia](../baseline/README.md#resultados-del-minigolfo) es −0,0923 BPB (−7,90 %). Se comparan las dos recetas completas. Esta ejecución por sí sola no permite atribuir la mejora a un componente.

| Corte y pesos | ES | CA | GL | EU | Cauce | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_010.zip) | 1,2408 | 1,4033 | 1,4605 | 1,6177 | 1,3926 | 1,8543 | −0,4617 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_025.zip) | 1,1244 | 1,2702 | 1,3283 | 1,4737 | 1,2642 | 1,4128 | −0,1486 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_050.zip) | 1,0727 | 1,1994 | 1,2572 | 1,3897 | 1,1983 | 1,2650 | −0,0667 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_075.zip) | 1,0169 | 1,1350 | 1,1952 | 1,3140 | 1,1356 | 1,1976 | −0,0620 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_100.zip) | 0,9688 | 1,0750 | 1,1316 | 1,2383 | 1,0765 | 1,1688 | −0,0923 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) |

[Archivos de la ejecución](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101) · [SHA-256 de las descargas](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/SHA256SUMS) · [Resumen y hashes de los pesos](resumen_minigolfo.json)

Una NVIDIA H200, 907,27 s de entrenamiento (0,2520 h de GPU), 551.103 tokens/s y 27,18 GiB de pico asignado por el proceso de entrenamiento. El cronómetro incluye compilación y guardados intermedios. La evaluación se solapó con el entrenamiento en la misma GPU. La medición termina tras la última actualización, antes del guardado y examen finales. El comparador usa el BPB sin redondear y resta la referencia publicada a cuatro decimales.

## Modelo y cómputo

Son 12 capas de ancho 768, 12 cabezas de 64, RoPE, RMSNorm en la entrada de cada subcapa y en Q/K, y MLP ReLU² de 2.432. Cada capa puede recuperar el embedding inicial mediante una escala aprendida por canal. La salida proyecta el estado antes de usar la matriz de embeddings compartida.

En la posición *t* solo se puede copiar una entrada *j ≤ t*. La clave combina los estados de *j* y *j − 1*. Cada EOS reinicia los candidatos del puntero. La atención del tronco sigue siendo causal sobre toda la fila. El objetivo solo interviene al calcular la pérdida. [Las pruebas](test_cauce.py) comparan la pérdida con la distribución completa, verifican la invariancia al cambiar el sufijo y recargan un checkpoint.

| Componente | FLOPs de entrenamiento |
|---|---:|
| 6 × 86.468.496 parámetros × 500 M tokens | 259.405.488.000.000.000 |
| QK y AV causales más la matriz completa de copia | 27.867.648.000.000.000 |
| Cinco iteraciones de Newton–Schulz por paso de Muon | 6.772.123.238.400.000 |
| **Total estimado** | **294.045.259.238.400.000** |

Todos los parámetros están activos. Al cálculo denso del proyecto se le añaden `6 × tokens × ((T + 1) × ancho × capas + T × dimensión del puntero)` con T = 1.000 y puntero de 64. Para cada matriz de Muon de lados a ≤ b se añaden `10 × a² × (2b + a)` por paso. Es una estimación de operaciones matriciales, sin funciones escalares, movimiento de memoria ni evaluación. [El entrenador](train.py) comprueba el límite antes del primer paso.

## Reproducción

Desde la raíz, en Linux con Python 3.12 y una GPU BF16. Se usó `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. Los datos son las 500.000 primeras filas en orden de [la revisión oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). El entrenador comprueba los SHA-256 del primer parquet y del tokenizador.

```bash
python -m pip install torch==2.16.0 pyarrow==27.0.0 'lm_eval[hf]==0.4.13' transformers==4.57.6 datasets==4.4.2 accelerate==1.16.0 peft==0.22.0
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests
python cauce/test_cauce.py
python cauce/train.py --semilla 101 --micro 50
```

5.000 pasos de 100 filas en dos microlotes. Muon a 0,014 para las matrices del tronco y la proyección de lectura. AdamW para embeddings (0,0025), puntero y puerta (0,0015) y escalas (0,008). Calentamiento de 100 pasos, meseta y caída lineal al 3 % durante el último 45 %. Recorte global del gradiente a 1. Véase [optim.py](optim.py).

Para una prueba corta, añade `--hasta 2 --salida resultados/cauce/prueba`. Para continuar desde un corte completo, conserva la configuración y aumenta o elimina `--hasta`. Si el registro avanzó desde la última copia, el programa se detiene para evitar repetir datos sin advertencia.

## Evaluación

El checkpoint incorpora [el código del modelo](modeling_cauce.py). Revisa ese archivo antes de habilitar `trust_remote_code` en los pesos generados aquí. Se evalúa en FP32 sin límite, con la ventana de 1.000 y prefijo EOS.

```bash
run=resultados/cauce/s101
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf --model_args pretrained=$run/$ck,trust_remote_code=True,prefix_token_id=1 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16 --output_path "$run/evals/$ck"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/evals/$ck"
done
```

## Referencias

La mezcla se basa en los modelos con [puntero](https://arxiv.org/abs/1609.07843) y [generación con copia](https://arxiv.org/abs/1704.04368). La receta usa ideas de [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y el algoritmo [Muon de Keller Jordan y colaboradores](https://github.com/KellerJordan/Muon). Se conservan las [licencias y atribuciones del corpus y el examen](../README.md#licencia-y-contribuciones).
