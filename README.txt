mercado
libre

Data Analytics Engineer Challenge
Juan Diego Ospina Aguirre

Seller Clustering + GenAI Classifier
Segmentación de vendedores y clasificación semántica asistida por LLM

Resumen del Proyecto

Este proyecto desarrolla una solución analítica para segmentar sellers de Mercado Libre, evaluar su estructura comercial y extender la solución con capacidades de Inteligencia Artificial Generativa mediante embeddings + un modelo predictivo.

Incluye:

1. EDA -> EDA.ipynb
2. Clusterización a nivel seller -> Clusters.ipynb
3. Clasificador con embeddings + XGBoost -> Extension_GenAI.ipynb
4. ChatBot interactivo para uso comercial -> ChatBot.ipynb

Se recomienda crear un entorno virtual reproducible. Si no se crea, es muy probable que falle al instalar la librería sentence_transformers si aún no la tiene instalada. A continuación se explica el paso a paso para crear un ambiente nuevo en Anaconda Prompt para usar en jupyter: 

	En Anaconda Prompt:
	
		1. Crear ambiente virtual:

		conda create -n st_env python=3.10 -y

		2. Activar el ambiente:

		conda activate st_env

		3. Instalar dependencias:

		pip install -r requirements.txt

		4. Registrar el kernel en Jupyter:
	
		python -m ipykernel install --user --name st_env --display-name "SentenceTransformers Env"

		5. Abrir Jupyter y seleccionar el kernel nuevo arriba a la derecha en kernel.
	

1. Exploratory Data Analysis (EDA)

El análisis exploratorio se centró en identificar patrones de comportamiento por seller dado el objetivo de negocio.

Principales hallazgos:

Estructura de cola larga: La mayoría de sellers tiene inventarios pequeños; pocos concentran el volumen del marketplace.

Modelos de negocio distintos:

Sellers económicos con catálogo amplio

Sellers de ticket alto con catálogos pequeños

Sellers mixtos

Diferencias logísticas marcadas: Los mejores sellers tienen mayor presencia de logística Full/FBM.

Reputación correlacionada con volumen: Los sellers más grandes tienden a tener reputación verde.

Heterogeneidad en precios: Refleja distintos comportamientos comerciales.


2. Clusterización de Sellers

Se entrenaron varios modelos (KMeans, GMM, HDBSCAN), y el mejor resultado se obtuvo con KMeans = 4 clusters.
Clusters finales:

| ID  | Nombre                     | Descripción                                                                   |
| --- | -------------------------- | ----------------------------------------------------------------------------- |
|  2  |   Top Sellers              | Operación masiva, catálogo amplio, alta reputación, logística optimizada.     |
|  3  |   High-Potential Sellers   | Catálogo mediano, alta reputación. Operación ordenada y precios competitivos. |
|  1  |   Masive Sellers           | Catálogo mediano, baja reputación. Precios más elevados, operación estable.   |
|  0  |   Niche/New Sellers        | Catálogos pequeños, productos de nicho o sellers nuevos. Reputación variable. |


3. Extensión GenAI – Opción A - Clasificador con Embeddings

Se implementó un modelo híbrido:

Texto representativo del seller, basado en:

Top 5 productos
Categoría principal
Reputación

Representado mediante SentenceTransformer (all-MiniLM-L6-v2)

Variables numéricas añadidas al modelo:

n_items
total_stock
categories_count
avg_price
pct_items_discount
avg_discount_pct

Modelo final:

Embeddings: 384 dimensiones
Scaler: StandardScaler
Clasificador: XGBoost multi-clase

Exportado como xgb_seller_classifier.pkl

Permite clasificar un nuevo seller utilizando texto + datos numéricos.


4. ChatBot interactivo para clasificación

El archivo ChatBot.ipynb implementa un asistente que:

Pregunta por seller_id

Solicita top productos

Solicita categoría y reputación

Pide valores numéricos

Construye el text_repr

Clasifica al seller y devuelve un mensaje:

“El seller pertenece al cluster X.”
