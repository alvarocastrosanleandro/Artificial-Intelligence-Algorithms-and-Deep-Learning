#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
# ===================================================================
# Ampliación de Inteligencia Artificial, 2025-26
# PARTE I del trabajo práctico: Implementación de árboles de decisión 
#                               y random forests
# Dpto. de CC. de la Computación e I.A. (Univ. de Sevilla)
# ===================================================================


# --------------------------------------------------------------------------
# Autor(a) del trabajo:
#
# APELLIDOS: HOLGUÍN VALLADARES
# NOMBRE: ALEJANDRO 
#
# Segundo(a) componente (si se trata de un grupo):
#
# APELLIDOS: CASTRO SANLEANDRO
# NOMBRE: ÁLVARO
# ----------------------------------------------------------------------------


import math
import random
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd


# *****************************************
# CONJUNTOS DE DATOS A USAR EN ESTE TRABAJO
# *****************************************

from carga_datos import *    

# ===============================================
# EJERCICIO 2: IMPLEMENTACIÓN ÁRBOLES DE DECISIÓN
# ===============================================

class Nodo:
    def __init__(self, atributo=None, umbral=None, izq=None, der=None, distr=None, *, clase=None):
        self.atributo = atributo
        self.umbral = umbral
        self.izq = izq
        self.der = der
        self.distr = distr
        self.clase = clase
        
    def es_hoja(self):
        return self.clase is not None


class ClasificadorNoEntrenado(Exception):
    pass


def _entropia(y):
    """Calcula la entropía de un array de etiquetas."""
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    # Evitamos log(0)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def _ganancia_informacion(y, y_izq, y_der):
    """Calcula la ganancia de información de una partición."""
    n = len(y)
    if n == 0:
        return 0.0
    H_padre = _entropia(y)
    H_izq = _entropia(y_izq)
    H_der = _entropia(y_der)
    ganancia = H_padre - (len(y_izq) / n * H_izq + len(y_der) / n * H_der)
    return ganancia


def _mejor_particion(X, y, atributos, prop_umbral):
    """
    Encuentra el mejor atributo y umbral para particionar.
    
    Usa sólo los atributos en la lista 'atributos'.
    Considera como umbrales candidatos los puntos medios entre pares de
    valores consecutivos con cambio de clase, calculados sobre una muestra
    aleatoria de proporción prop_umbral.
    
    Retorna (mejor_atributo, mejor_umbral, mejor_ganancia).
    """
    mejor_ganancia = -1
    mejor_atributo = None
    mejor_umbral = None
    
    n = len(y)
    n_muestra = max(1, round(n * prop_umbral))
    
    for atr in atributos:
        # Selección aleatoria de la muestra de ejemplos para calcular umbrales
        if n_muestra < n:
            idx_muestra = np.random.choice(n, size=n_muestra, replace=False)
        else:
            idx_muestra = np.arange(n)
        
        vals_muestra = X[idx_muestra, atr]
        clases_muestra = y[idx_muestra]
        
        # Ordenar por valor del atributo
        orden = np.argsort(vals_muestra)
        vals_ord = vals_muestra[orden]
        clases_ord = clases_muestra[orden]
        
        # Calcular umbrales candidatos: puntos medios entre pares con cambio de clase
        umbrales_candidatos = []
        for i in range(len(vals_ord) - 1):
            if clases_ord[i] != clases_ord[i + 1]:
                umbral = (vals_ord[i] + vals_ord[i + 1]) / 2.0
                umbrales_candidatos.append(umbral)
        
        # Eliminar umbrales duplicados
        umbrales_candidatos = list(set(umbrales_candidatos))
        
        # Evaluar cada umbral candidato sobre TODOS los ejemplos del nodo
        for umbral in umbrales_candidatos:
            mask_izq = X[:, atr] <= umbral
            mask_der = ~mask_izq
            
            # Necesitamos al menos un ejemplo en cada lado
            if mask_izq.sum() == 0 or mask_der.sum() == 0:
                continue
            
            ganancia = _ganancia_informacion(y, y[mask_izq], y[mask_der])
            
            if ganancia > mejor_ganancia:
                mejor_ganancia = ganancia
                mejor_atributo = atr
                mejor_umbral = umbral
    
    return mejor_atributo, mejor_umbral, mejor_ganancia


def _construye_arbol(X, y, atributos, min_ejemplos_nodo_interior, max_prof, prop_umbral, prof=0):
    """
    Construye recursivamente un árbol de decisión.
    
    Parámetros:
    -----------
    X, y                      : datos de entrenamiento del nodo actual
    atributos                 : lista de índices de atributos a considerar (fija para todo el árbol)
    min_ejemplos_nodo_interior: mínimo de ejemplos para expandir un nodo
    max_prof                  : profundidad máxima
    prop_umbral               : proporción de ejemplos para calcular umbrales candidatos
    prof                      : profundidad actual
    
    Retorna:
    --------
    Un objeto Nodo (hoja o interior).
    """
    clases_unicas = np.unique(y)
    distr = {c: int(np.sum(y == c)) for c in clases_unicas}
    
    # Clase mayoritaria (en caso de empate, la primera en orden)
    clase_mayoritaria = max(distr, key=lambda c: (distr[c], str(c)))
    
    # Condiciones de parada
    condicion_prof = prof >= max_prof
    condicion_min = len(y) < min_ejemplos_nodo_interior
    condicion_pura = len(clases_unicas) == 1
    
    if condicion_prof or condicion_min or condicion_pura:
        return Nodo(distr=distr, clase=clase_mayoritaria)
    
    # Buscar la mejor partición
    mejor_atr, mejor_umbral, mejor_ganancia = _mejor_particion(X, y, atributos, prop_umbral)
    
    # Si no hay partición útil (ganancia nula o ningún umbral candidato), hacemos hoja
    if mejor_atr is None or mejor_ganancia <= 0:
        return Nodo(distr=distr, clase=clase_mayoritaria)
    
    # Particionar
    mask_izq = X[:, mejor_atr] <= mejor_umbral
    mask_der = ~mask_izq
    
    X_izq, y_izq = X[mask_izq], y[mask_izq]
    X_der, y_der = X[mask_der], y[mask_der]
    
    # Si una partición queda vacía, hacemos hoja
    if len(y_izq) == 0 or len(y_der) == 0:
        return Nodo(distr=distr, clase=clase_mayoritaria)
    
    # Llamadas recursivas
    hijo_izq = _construye_arbol(X_izq, y_izq, atributos, min_ejemplos_nodo_interior,
                                 max_prof, prop_umbral, prof + 1)
    hijo_der = _construye_arbol(X_der, y_der, atributos, min_ejemplos_nodo_interior,
                                 max_prof, prop_umbral, prof + 1)
    
    return Nodo(atributo=mejor_atr, umbral=mejor_umbral,
                izq=hijo_izq, der=hijo_der, distr=distr)


def _clasifica_ejemplo(nodo, x):
    """Clasifica un único ejemplo recorriendo el árbol desde 'nodo'."""
    if nodo.es_hoja():
        return nodo.clase
    if x[nodo.atributo] <= nodo.umbral:
        return _clasifica_ejemplo(nodo.izq, x)
    else:
        return _clasifica_ejemplo(nodo.der, x)


def _clasifica_prob_ejemplo(nodo, x):
    """
    Devuelve la distribución de probabilidad del nodo hoja alcanzado
    por el ejemplo x.
    """
    if nodo.es_hoja():
        total = sum(nodo.distr.values())
        return {c: v / total for c, v in nodo.distr.items()}
    if x[nodo.atributo] <= nodo.umbral:
        return _clasifica_prob_ejemplo(nodo.izq, x)
    else:
        return _clasifica_prob_ejemplo(nodo.der, x)


def _imprime_arbol_aux(nodo, nombre_atrs, nombre_clase, indent=0):
    """Función auxiliar recursiva para imprimir el árbol."""
    prefix = "     " * indent
    if nodo.es_hoja():
        print(f"{prefix}{nombre_clase}: {nodo.clase} -- {nodo.distr}")
    else:
        nombre_atr = nombre_atrs[nodo.atributo]
        print(f"{prefix}{nombre_atr} <= {nodo.umbral:.3f}")
        _imprime_arbol_aux(nodo.izq, nombre_atrs, nombre_clase, indent + 1)
        print(f"{prefix}{nombre_atr} > {nodo.umbral:.3f}")
        _imprime_arbol_aux(nodo.der, nombre_atrs, nombre_clase, indent + 1)


class ArbolDecision:
    """
    Árbol de decisión binario entrenado con el algoritmo CART usando
    ganancia de información (entropía) como criterio de partición.
    """
    
    def __init__(self, min_ejemplos_nodo_interior=5, max_prof=10, n_atrs=10, prop_umbral=1.0):
        """
        Parámetros:
        -----------
        min_ejemplos_nodo_interior : mínimo número de ejemplos en un nodo para expandirlo
        max_prof                   : profundidad máxima del árbol
        n_atrs                     : número de atributos candidatos (seleccionados aleatoriamente)
        prop_umbral                : proporción de ejemplos a considerar para hallar umbrales candidatos
        """
        self.min_ejemplos_nodo_interior = min_ejemplos_nodo_interior
        self.max_prof = max_prof
        self.n_atrs = n_atrs
        self.prop_umbral = prop_umbral
        self._raiz = None
    
    def entrena(self, X, y):
        """
        Entrena el árbol de decisión con los datos X e y.
        
        Parámetros:
        -----------

    
        X : array numpy (n_ejemplos, n_atributos)
        y : array numpy (n_ejemplos,)
        """
        n_total_atrs = X.shape[1]
        # Selección aleatoria de atributos (sin reemplazo, igual para todo el árbol)
        n_atrs_efectivo = min(self.n_atrs, n_total_atrs)
        atributos = sorted(
            np.random.choice(n_total_atrs, size=n_atrs_efectivo, replace=False).tolist()
        )
        
        self._raiz = _construye_arbol(
            X, y, atributos,
            self.min_ejemplos_nodo_interior,
            self.max_prof,
            self.prop_umbral,
            prof=0
        )
    
    def clasifica(self, X):
        """
        Clasifica todos los ejemplos en X.
        
        Parámetros:
        -----------
        X : array numpy (n_ejemplos, n_atributos)
        
        Retorna:
        --------
        Array numpy con las clases predichas.
        """
        if self._raiz is None:
            raise ClasificadorNoEntrenado("El árbol no ha sido entrenado todavía.")
        return np.array([_clasifica_ejemplo(self._raiz, x) for x in X])
    
    def clasifica_prob(self, x):
        """
        Devuelve la probabilidad predicha de cada clase para el ejemplo x.
        
        Parámetros:
        -----------
        x : array numpy de una sola instancia (n_atributos,)
        
        Retorna:
        --------
        Diccionario {clase: probabilidad}
        """
        if self._raiz is None:
            raise ClasificadorNoEntrenado("El árbol no ha sido entrenado todavía.")
        return _clasifica_prob_ejemplo(self._raiz, x)
    
    def imprime_arbol(self, nombre_atrs, nombre_clase):
        """
        Imprime el árbol de decisión aprendido.
        
        Parámetros:
        -----------
        nombre_atrs  : lista con el nombre de cada atributo (por índice de columna)
        nombre_clase : nombre del atributo de clasificación
        """
        if self._raiz is None:
            raise ClasificadorNoEntrenado("El árbol no ha sido entrenado todavía.")
        _imprime_arbol_aux(self._raiz, nombre_atrs, nombre_clase, indent=0)


# =============================================
# EJERCICIO 3: IMPLEMENTACIÓN DE RANDOM FORESTS
# =============================================

class RandomForest:
    """
    Clasificador Random Forest basado en la clase ArbolDecision.
    
    Cada árbol se entrena sobre una muestra con reemplazo del conjunto de
    entrenamiento original, y usa un subconjunto aleatorio de atributos
    (el mismo para todo el árbol, no en cada nodo).
    """
    
    def __init__(self, n_arboles=5, prop_muestras=1.0,
                 min_ejemplos_nodo_interior=5, max_prof=10,
                 n_atrs=10, prop_umbral=1.0):
        """
        Parámetros:
        -----------
        n_arboles                  : número de árboles del ensemble
        prop_muestras              : proporción de ejemplos a muestrear (con reemplazo) para cada árbol
        min_ejemplos_nodo_interior : parámetro trasladado a ArbolDecision
        max_prof                   : parámetro trasladado a ArbolDecision
        n_atrs                     : parámetro trasladado a ArbolDecision
        prop_umbral                : parámetro trasladado a ArbolDecision
        """
        self.n_arboles = n_arboles
        self.prop_muestras = prop_muestras
        self.min_ejemplos_nodo_interior = min_ejemplos_nodo_interior
        self.max_prof = max_prof
        self.n_atrs = n_atrs
        self.prop_umbral = prop_umbral
        self._arboles = []
    
    def entrena(self, X, y):
        """
        Entrena el Random Forest.
        
        Parámetros:
        -----------
        X : array numpy (n_ejemplos, n_atributos)
        y : array numpy (n_ejemplos,)
        """
        n = X.shape[0]
        n_muestra = max(1, round(n * self.prop_muestras))
        self._arboles = []
        
        for _ in range(self.n_arboles):
            # Muestreo con reemplazo
            idx = np.random.choice(n, size=n_muestra, replace=True)
            X_boot = X[idx]
            y_boot = y[idx]
            
            arbol = ArbolDecision(
                min_ejemplos_nodo_interior=self.min_ejemplos_nodo_interior,
                max_prof=self.max_prof,
                n_atrs=self.n_atrs,
                prop_umbral=self.prop_umbral
            )
            arbol.entrena(X_boot, y_boot)
            self._arboles.append(arbol)
    
    def clasifica(self, X):
        """
        Clasifica los ejemplos en X por votación mayoritaria de los árboles.
        
        Parámetros:
        -----------
        X : array numpy (n_ejemplos, n_atributos)
        
        Retorna:
        --------
        Array numpy con las clases predichas.
        """
        if not self._arboles:
            raise ClasificadorNoEntrenado("El Random Forest no ha sido entrenado todavía.")
        
        # Matriz de predicciones: filas=árboles, columnas=ejemplos
        predicciones = np.array([arbol.clasifica(X) for arbol in self._arboles])
        
        # Votación mayoritaria por ejemplo
        n_ejemplos = X.shape[0]
        resultado = []
        for j in range(n_ejemplos):
            votos = predicciones[:, j]
            clases, counts = np.unique(votos, return_counts=True)
            resultado.append(clases[np.argmax(counts)])
        
        return np.array(resultado)


# =========================================
# FUNCIÓN DE RENDIMIENTO
# =========================================

def rendimiento(clasif, X, y):
    return sum(clasif.clasifica(X) == y) / X.shape[0]


# =========================================
# EJERCICIO 4: PREPARACIÓN DE DATASETS
# =========================================

# ------ 4.1a CRÉDITO ------

import os

def carga_credito():
    """Carga y prepara el dataset de crédito."""
    df = pd.read_csv("datos/credito.csv")
    X_credito_raw = df.iloc[:, :6].values
    y_credito = df.iloc[:, 6].values
    
    enc = OrdinalEncoder()
    X_credito = enc.fit_transform(X_credito_raw)
    return X_credito, y_credito

try:
    X_credito, y_credito = carga_credito()
    X_train_credito, X_test_credito, y_train_credito, y_test_credito = \
        particion_entr_prueba(X_credito, y_credito, test=0.2)
except FileNotFoundError:
    print("AVISO: No se encontró datos/credito.csv")


# ------ 4.1b ADULT DATASET ------

def carga_adult():
    """Carga y prepara el AdultDataset."""
    df = pd.read_csv("datos/adultDataset.csv", header=None)
    X_raw = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    # Las 4 primeras columnas ya son numéricas; codificar las demás
    enc = OrdinalEncoder()
    X_cat = enc.fit_transform(X_raw[:, 4:])
    X = np.hstack([X_raw[:, :4].astype(float), X_cat])
    return X, y

try:
    X_adult, y_adult = carga_adult()
    X_train_adult, X_test_adult, y_train_adult, y_test_adult = \
        particion_entr_prueba(X_adult, y_adult, test=0.2)
except FileNotFoundError:
    print("AVISO: No se encontró datos/adultDataset.csv")


# ------ 4.1c DÍGITOS ------

def carga_digitos(fichero_imgs, fichero_etiquetas, ancho=28, alto=28):
    """
    Lee un fichero de imágenes de dígitos escritos a mano en formato texto
    (caracteres ' ', '+', '#') y el fichero de etiquetas correspondiente.
    
    Cada pixel se codifica como 0 (espacio) o 1 ('+' o '#').
    
    Retorna:
    --------
    X : array numpy (n_imgs, ancho*alto) con los pixeles aplanados
    y : array numpy (n_imgs,) con los dígitos (enteros 0-9)
    """
    with open(fichero_imgs, 'r') as f:
        lineas = f.readlines()
    
    with open(fichero_etiquetas, 'r') as f:
        etiquetas = [int(l.strip()) for l in f if l.strip() != '']
    
    n_imgs = len(etiquetas)
    X = np.zeros((n_imgs, ancho * alto), dtype=np.float64)
    
    for i in range(n_imgs):
        inicio = i * alto
        for fila in range(alto):
            linea = lineas[inicio + fila] if inicio + fila < len(lineas) else ''
            # Completar con espacios si la línea es corta
            linea = linea.rstrip('\n')
            for col in range(ancho):
                c = linea[col] if col < len(linea) else ' '
                X[i, fila * ancho + col] = 0 if c == ' ' else 1
    
    y = np.array(etiquetas)
    return X, y

try:
    X_train_dg, y_train_dg = carga_digitos(
        "datos/digitdata/trainingimages",
        "datos/digitdata/traininglabels"
    )
    X_valid_dg, y_valid_dg = carga_digitos(
        "datos/digitdata/validationimages",
        "datos/digitdata/validationlabels"
    )
    X_test_dg, y_test_dg = carga_digitos(
        "datos/digitdata/testimages",
        "datos/digitdata/testlabels"
    )
except FileNotFoundError:
    print("AVISO: No se encontraron los ficheros de dígitos en datos/digitdata/")


# ========================================================================================
# EJEMPLOS DE PRUEBA (DESCOMENTAR PARA LA PRESENTACIÓN)
# ========================================================================================

# print("************ PRUEBAS EJERCICIO 1:")
# print("**********************************\n")
# Xe_votos,Xp_votos,ye_votos,yp_votos=particion_entr_prueba(X_votos,y_votos,test=1/3)
# print("Partición votos: ",y_votos.shape[0],ye_votos.shape[0],yp_votos.shape[0])
# print("Proporción original en votos: ",np.unique(y_votos,return_counts=True))
# print("Estratificación entrenamiento en votos: ",np.unique(ye_votos,return_counts=True))
# print("Estratificación prueba en votos: ",np.unique(yp_votos,return_counts=True))
# print("\n")
# Xev_cancer,Xp_cancer,yev_cancer,yp_cancer=particion_entr_prueba(X_cancer,y_cancer,test=0.2)
# print("Proporción original en cáncer: ", np.unique(y_cancer,return_counts=True))
# print("Estratificación entr-val en cáncer: ",np.unique(yev_cancer,return_counts=True))
# print("Estratificación prueba en cáncer: ",np.unique(yp_cancer,return_counts=True))
# Xe_cancer,Xv_cancer,ye_cancer,yv_cancer=particion_entr_prueba(Xev_cancer,yev_cancer,test=0.2)
# print("Estratificación entrenamiento cáncer: ", np.unique(ye_cancer,return_counts=True))
# print("Estratificación validación cáncer: ",np.unique(yv_cancer,return_counts=True))
# print("\n")
# Xe_credito,Xp_credito,ye_credito,yp_credito=particion_entr_prueba(X_credito,y_credito,test=0.4)
# print("Estratificación entrenamiento crédito: ",np.unique(ye_credito,return_counts=True))
# print("Estratificación prueba crédito: ",np.unique(yp_credito,return_counts=True))
# print("\n\n\n")


# print("************ PRUEBAS EJERCICIO 2:")
# print("**********************************\n")

# clf_titanic = ArbolDecision(max_prof=3,min_ejemplos_nodo_interior=5,n_atrs=3)
# clf_titanic.entrena(X_train_titanic, y_train_titanic)
# clf_titanic.imprime_arbol(["Pclass", "Mujer", "Edad"],"Sobrevive")
# rend_train_titanic = rendimiento(clf_titanic,X_train_titanic,y_train_titanic)
# rend_test_titanic = rendimiento(clf_titanic,X_test_titanic,y_test_titanic)
# print(f"****** Rendimiento DT titanic train: {rend_train_titanic}")
# print(f"****** Rendimiento DT titanic test: {rend_test_titanic}\n\n\n\n ")

# clf_votos = ArbolDecision(min_ejemplos_nodo_interior=3,max_prof=5,n_atrs=16)
# clf_votos.entrena(Xe_votos, ye_votos)
# nombre_atrs_votos=[f"Votación {i}" for i in range(1,17)]
# clf_votos.imprime_arbol(nombre_atrs_votos,"Partido")
# rend_train_votos = rendimiento(clf_votos,Xe_votos,ye_votos)
# rend_test_votos = rendimiento(clf_votos,Xp_votos,yp_votos)
# print(f"****** Rendimiento DT votos en train: {rend_train_votos}")
# print(f"****** Rendimiento DT votos en test:  {rend_test_votos}\n\n\n\n")

# clf_iris = ArbolDecision(max_prof=3,n_atrs=4)
# clf_iris.entrena(X_train_iris, y_train_iris)
# clf_iris.imprime_arbol(["Long. Sépalo", "Anch. Sépalo", "Long. Pétalo", "Anch. Pétalo"],"Clase")
# rend_train_iris = rendimiento(clf_iris,X_train_iris,y_train_iris)
# rend_test_iris = rendimiento(clf_iris,X_test_iris,y_test_iris)
# print(f"********************* Rendimiento DT iris train: {rend_train_iris}")
# print(f"********************* Rendimiento DT iris test: {rend_test_iris}\n\n\n\n ")

# clf_cancer = ArbolDecision(min_ejemplos_nodo_interior=3,max_prof=10,n_atrs=15)
# clf_cancer.entrena(Xev_cancer, yev_cancer)
# nombre_atrs_cancer=['mean radius', 'mean texture', 'mean perimeter', 'mean area',
#         'mean smoothness', 'mean compactness', 'mean concavity',
#         'mean concave points', 'mean symmetry', 'mean fractal dimension',
#         'radius error', 'texture error', 'perimeter error', 'area error',
#         'smoothness error', 'compactness error', 'concavity error',
#         'concave points error', 'symmetry error',
#         'fractal dimension error', 'worst radius', 'worst texture',
#         'worst perimeter', 'worst area', 'worst smoothness',
#         'worst compactness', 'worst concavity', 'worst concave points',
#         'worst symmetry', 'worst fractal dimension']
# clf_cancer.imprime_arbol(nombre_atrs_cancer,"Es benigno")
# rend_train_cancer = rendimiento(clf_cancer,Xev_cancer,yev_cancer)
# rend_test_cancer = rendimiento(clf_cancer,Xp_cancer,yp_cancer)
# print(f"***** Rendimiento DT cancer en train: {rend_train_cancer}")
# print(f"***** Rendimiento DT cancer en test: {rend_test_cancer}\n\n\n")


# print("************ RENDIMIENTOS FINALES RANDOM FOREST")
# print("************************************************\n")

# # Ajuste de hiperparámetros realizado en el ejercicio 4:
# # - IMDB: n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=3,
# #         max_prof=12, n_atrs=50, prop_umbral=0.7
# # - Crédito: n_arboles=15, prop_muestras=1.0, min_ejemplos_nodo_interior=3,
# #            max_prof=10, n_atrs=4, prop_umbral=0.9
# # - Adult: n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=5,
# #          max_prof=15, n_atrs=7, prop_umbral=0.7
# # - Dígitos: n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=3,
# #            max_prof=20, n_atrs=150, prop_umbral=0.5

# print("==== MEJOR RENDIMIENTO RANDOM FOREST SOBRE IMDB:")
# RF_IMDB = RandomForest(n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=3,
#                        max_prof=12, n_atrs=50, prop_umbral=0.7)
# RF_IMDB.entrena(X_train_imdb, y_train_imdb)
# print("Rendimiento RF entrenamiento sobre imdb: ", rendimiento(RF_IMDB, X_train_imdb, y_train_imdb))
# print("Rendimiento RF test sobre imdb: ", rendimiento(RF_IMDB, X_test_imdb, y_test_imdb))
# print("\n")

# print("==== MEJOR RENDIMIENTO RANDOM FOREST SOBRE CRÉDITO:")
# RF_CREDITO = RandomForest(n_arboles=15, prop_muestras=1.0, min_ejemplos_nodo_interior=3,
#                           max_prof=10, n_atrs=4, prop_umbral=0.9)
# RF_CREDITO.entrena(X_train_credito, y_train_credito)
# print("Rendimiento RF entrenamiento sobre crédito: ", rendimiento(RF_CREDITO, X_train_credito, y_train_credito))
# print("Rendimiento RF test sobre crédito: ", rendimiento(RF_CREDITO, X_test_credito, y_test_credito))
# print("\n")

# print("==== MEJOR RENDIMIENTO RF SOBRE ADULT:")
# RF_ADULT = RandomForest(n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=5,
#                         max_prof=15, n_atrs=7, prop_umbral=0.7)
# RF_ADULT.entrena(X_train_adult, y_train_adult)
# print("Rendimiento RF entrenamiento sobre adult: ", rendimiento(RF_ADULT, X_train_adult, y_train_adult))
# print("Rendimiento RF test sobre adult: ", rendimiento(RF_ADULT, X_test_adult, y_test_adult))
# print("\n")

# print("==== MEJOR RENDIMIENTO RF SOBRE DIGITOS:")
# RF_DG = RandomForest(n_arboles=20, prop_muestras=0.8, min_ejemplos_nodo_interior=3,
#                      max_prof=20, n_atrs=150, prop_umbral=0.5)
# RF_DG.entrena(X_train_dg, y_train_dg)
# print("Rendimiento RF entrenamiento sobre dígitos: ", rendimiento(RF_DG, X_train_dg, y_train_dg))
# print("Rendimiento RF validación sobre dígitos: ", rendimiento(RF_DG, X_valid_dg, y_valid_dg))
# print("Rendimiento RF test sobre dígitos: ", rendimiento(RF_DG, X_test_dg, y_test_dg))